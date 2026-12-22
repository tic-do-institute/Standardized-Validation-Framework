#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 2 Upstream Verification & End-to-End Raw-to-Master Smoke Suite
  1. Algorithmic equivalence test: sampen_kdtree_exact vs reference sampen_pure (max diff < 1e-14).
  2. Full 80-subject SI Table S10 ds008104 channel-order verification from raw BIDS channels.tsv.
  3. Isolated 5-dataset raw-to-master smoke test (using raw_work_smoke/, never touching derived_data/):
     Reprocesses representative subjects directly from OpenNeuro BIDS via Modules 01-04
     and compares every epoch against the locked Step 1 master CSVs:
       - ds003655: 1 subject
       - ds003838: 1 subject (including BIDS beh.tsv integration)
       - ds005095: 1 subject
       - ds006040: sub-006 (includes recovered run-3 with out-of-task NaNs)
       - ds008104: sub-002 (native 64ch) & sub-005 (EXG1-EXG8 standardized to pure 64ch)
"""
from __future__ import annotations

import argparse
import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DEFAULT))

from src.common_stats import load_configs, load_locked_dataset, normalize_subject_id

NON_EEG_RE = re.compile(
    r"^(ECG|EKG|PPG|EOG|HEOG|VEOG|EXG\d*|Status|STI\d*|Trigger|Resp|GSR|EMG|Pupil|MISC)",
    re.I,
)


def test_sampen_equivalence() -> None:
    m03 = importlib.import_module("src.03_extract_eeg_features")
    rng = np.random.default_rng(20261221)
    for n_len in [501, 1250, 1376]:
        sig = rng.normal(size=n_len)
        v_pure = m03.sampen_pure(sig)
        v_kd = m03.sampen_kdtree_exact(sig)
        diff = abs(v_pure - v_kd)
        assert diff < 1e-14, f"SampEn mismatch for n={n_len}: diff={diff}"
        print(f"  [PASS] SampEn equivalence (n={n_len}): pure={v_pure:.12f}, kdtree={v_kd:.12f}, diff={diff:.2e}")


def test_table_s10_full_80_subjects(repo_root: Path, bids_root: Path) -> None:
    ds_cfg, _ = load_configs(repo_root)
    subjs = ds_cfg["datasets"]["ds008104"]["target_subjects"]
    bids81 = bids_root / "ds008104"

    ref_chs = None
    rows = []
    for s_id in subjs:
        tsv = bids81 / f"sub-{s_id}" / "eeg" / f"sub-{s_id}_task-FNReffortstudy_channels.tsv"
        chs = pd.read_csv(tsv, sep="\t")["name"].astype(str).str.strip().tolist()
        if len(chs) == 64 and ref_chs is None:
            ref_chs = list(chs)
        pure_64 = [c for c in chs if not NON_EEG_RE.search(c)]
        exg = [c for c in chs if NON_EEG_RE.search(c)]
        rows.append({
            "subject": f"sub-{s_id}",
            "raw_n_channels": len(chs),
            "pure_eeg_n_channels": len(pure_64),
            "dropped_non_eeg": ",".join(exg),
            "pure_64_list": pure_64,
        })

    assert ref_chs is not None and len(ref_chs) == 64
    for r in rows:
        r["exact_64ch_order_match"] = bool(r["pure_64_list"] == ref_chs)
        del r["pure_64_list"]

    df_s10 = pd.DataFrame(rows)
    out_csv = repo_root / "results" / "supplementary" / "table_s10_ds008104_channel_standardization.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_s10.to_csv(out_csv, index=False)

    n_exact = int(df_s10["exact_64ch_order_match"].sum())
    n_exg = int((df_s10["raw_n_channels"] == 72).sum())
    assert n_exact == 80 and n_exg == 7, f"Table S10 failed: exact={n_exact}/80, exg={n_exg}/7"
    print(f"  [PASS] SI Table S10 full 80-subject BIDS verification: 80/80 exact 64ch match ({n_exg} EXG standardized) -> {out_csv}")


def run_raw_smoke_verification(repo_root: Path, bids_root: Path, data_root: Path, workers: int = 4) -> None:
    print("=" * 84)
    print(" STEP 2 UPSTREAM VERIFICATION & 5-DATASET RAW-TO-MASTER SMOKE TEST")
    print("=" * 84)

    print("\n[1] ALGORITHMIC EQUIVALENCE (SampEn cKDTree vs Reference Pure NumPy)")
    test_sampen_equivalence()

    print("\n[2] FULL 80-SUBJECT SI TABLE S10 CHANNEL STANDARDIZATION AUDIT")
    test_table_s10_full_80_subjects(repo_root, bids_root)

    print("\n[3] ISOLATED 5-DATASET RAW-TO-MASTER SMOKE TEST (raw_work_smoke/)")
    ds_cfg, _ = load_configs(repo_root)

    smoke_subjects = {}
    for ds_name in ["ds003655", "ds003838", "ds005095"]:
        df_lock = load_locked_dataset(ds_name, ds_cfg, repo_root, data_root)
        first_sub = sorted(df_lock["subject"].map(normalize_subject_id).unique())[0]
        smoke_subjects[ds_name] = [first_sub]
    smoke_subjects["ds006040"] = ["006"]           # Includes recovered run-3 (out-of-task NaNs)
    smoke_subjects["ds008104"] = ["002", "005"]    # Native 64ch + EXG1-EXG8 standardized 72->64ch

    print(f"  Representative subjects: {smoke_subjects}")

    smoke_work = repo_root / "raw_work_smoke"
    smoke_derived = smoke_work / "derived_data"
    smoke_work.mkdir(parents=True, exist_ok=True)

    m01 = importlib.import_module("src.01_load_and_validate_bids")
    m02 = importlib.import_module("src.02_preprocess_and_epoch")
    m03 = importlib.import_module("src.03_extract_eeg_features")
    m04 = importlib.import_module("src.04_build_master_matrices")

    m01.validate_bids_inputs(repo_root, bids_root)
    m02.run_preprocess_and_epoch(
        repo_root, bids_root, smoke_work, subject_map=smoke_subjects, overwrite=True
    )
    m03.run_extract_eeg_features(
        repo_root, smoke_work, max_workers=workers, overwrite=True
    )
    written = m04.run_build_master_matrices(
        repo_root, bids_root, smoke_work, derived_out_dir=smoke_derived, is_subset=True
    )

    print("\n[4] NUMERICAL COMPARISON: REPROCESSED FROM RAW vs LOCKED MASTER CSV")
    failures = []
    for ds_name, gen_path in written.items():
        df_gen = pd.read_csv(gen_path)
        df_gen["subject_norm"] = df_gen["subject"].map(normalize_subject_id)

        df_ref = load_locked_dataset(ds_name, ds_cfg, repo_root, data_root)
        df_ref["subject_norm"] = df_ref["subject"].map(normalize_subject_id)
        df_ref = df_ref[df_ref["subject_norm"].isin(smoke_subjects[ds_name])].copy()

        key_cols = ["subject_norm", "run_norm", "epoch_index"] if ds_name == "ds006040" else ["subject_norm", "trial_index"]
        if ds_name == "ds006040":
            df_gen["run_norm"] = df_gen["run_norm"].astype(str).str.strip()
            df_ref["run_norm"] = df_ref["run_norm"].astype(str).str.strip()

        mrg = pd.merge(df_gen, df_ref, on=key_cols, suffixes=("_raw", "_ref"), how="outer", indicator=True)
        n_both = int((mrg["_merge"] == "both").sum())
        n_gen = len(df_gen)
        n_ref = len(df_ref)

        count_ok = (n_gen == n_ref == n_both)
        if not count_ok:
            failures.append(f"{ds_name} row count mismatch: raw={n_gen}, ref={n_ref}, matched={n_both}")
            print(f"  [FAIL] {ds_name}: raw={n_gen}, ref={n_ref}, matched={n_both}")
            continue

        both = mrg[mrg["_merge"] == "both"]
        stat_parts = []
        ds_ok = True
        for col in ["spectral_exponent", "lzc", "sampen", "ep_mean_r2", "ep_mean_err"]:
            a = both[f"{col}_raw"].to_numpy(dtype=float)
            b = both[f"{col}_ref"].to_numpy(dtype=float)
            max_abs = float(np.max(np.abs(a - b)))
            corr = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 0 and np.std(b) > 0) else 1.0
            stat_parts.append(f"{col}: max|d|={max_abs:.2e}, r={corr:.6f}")
            tol_abs = 1e-6 if ds_name == "ds006040" else 5e-3
            if max_abs > tol_abs and corr < 0.999:
                ds_ok = False
                failures.append(f"{ds_name}.{col}: max|d|={max_abs:.3e}, r={corr:.6f}")

        status = "PASS" if ds_ok else "FAIL"
        print(f"  [{status}] {ds_name} (n_epochs={n_both}): " + " | ".join(stat_parts))

    print("\n" + "=" * 84)
    if failures:
        print(f" RAW SMOKE SUITE FAILED: {len(failures)} check(s) failed:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print(" ALL STEP 2 UPSTREAM & RAW-TO-MASTER SMOKE CHECKS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_raw_smoke_verification(
        args.repo_root.resolve(), args.bids_root.resolve(), args.data_root.resolve(), workers=args.workers
    )
