#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Upstream Raw-Data Verification & End-to-End Raw-to-Master Smoke Suite (v2.1.3-rsos)
#   1. Algorithmic equivalence test: sampen_kdtree_exact vs reference sampen_pure (< 1e-14).
#   2. Full 81-subject SI Table S10 ds008104 channel-order verification from raw BIDS channels.tsv
#      (writes check CSV to raw_work_smoke/ so published results/supplementary/ is never overwritten).
#   3. Full 65-subject / 7,008-trial ds003838 independent behavioral re-scoring from raw BIDS *_beh.tsv
#      plus EEG final-digit marker vs triggerCorrect final-bit verification from raw BIDS *_events.tsv.
#   4. Isolated 5-dataset raw-to-master smoke test including ds008104 sub-211 polyphase check (<= 2e-5, float32 FIF precision).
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


def _parse_digit_tokens(val: object) -> list[str]:
    s = str(val).strip()
    if s in ("", "nan", "n/a", "None"):
        return []
    if any(sep in s for sep in (",", " ", ";")):
        return [tok for tok in re.split(r"[\s,;]+", s) if tok]
    if s.endswith(".0"):
        s = s[:-2]
    return list(s)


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


def test_table_s10_full_subjects(repo_root: Path, bids_root: Path, tmp_dir: Path) -> None:
    ds_cfg, _ = load_configs(repo_root)
    spec81 = ds_cfg["datasets"]["ds008104"]
    subjs = list(spec81["target_subjects"])
    expected_subjects = int(spec81["expected_subjects"])
    expected_exg = sorted(normalize_subject_id(s) for s in spec81["exg_standardized_subjects"])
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
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_csv = tmp_dir / "table_s10_ds008104_bids_check.csv"
    df_s10.to_csv(tmp_csv, index=False)

    n_exact = int(df_s10["exact_64ch_order_match"].sum())
    actual_exg = sorted(
        normalize_subject_id(s) for s in df_s10.loc[df_s10["raw_n_channels"] == 72, "subject"]
    )
    assert len(df_s10) == n_exact == expected_subjects, (
        f"Table S10 failed: rows={len(df_s10)}, exact={n_exact}/{expected_subjects}"
    )
    assert df_s10["subject"].nunique() == expected_subjects, (
        f"Table S10 unique subject count mismatch: {df_s10['subject'].nunique()} != {expected_subjects}"
    )
    assert actual_exg == expected_exg and len(actual_exg) == 7, (
        f"Table S10 EXG subject mismatch: got {actual_exg}, expected {expected_exg}"
    )
    print(
        f"  [PASS] SI Table S10 full {expected_subjects}-subject BIDS verification: "
        f"{n_exact}/{expected_subjects} exact 64ch match (EXG 7/7 exact IDs) -> {tmp_csv}"
    )


def test_ds003838_behavioral_rescoring(repo_root: Path, bids_root: Path, data_root: Path) -> None:
    ds_cfg, _ = load_configs(repo_root)
    df38 = load_locked_dataset("ds003838", ds_cfg, repo_root, data_root)
    df38["subject_norm"] = df38["subject"].map(normalize_subject_id)
    bids38 = bids_root / "ds003838"

    n_tot, n_ncorr_ok, n_part_ok, n_acc_ok, n_trig_ok = 0, 0, 0, 0, 0
    for s_id in sorted(df38["subject_norm"].unique()):
        bfiles = [
            p for p in (bids38 / f"sub-{s_id}").rglob("*task-memory_beh.tsv")
            if "derivatives" not in str(p).lower()
        ]
        assert bfiles, f"Missing raw beh.tsv for ds003838 sub-{s_id}"
        bdf = pd.read_csv(bfiles[0], sep="\t", dtype=str)
        bdf["trial_int"] = pd.to_numeric(bdf["trial"], errors="raise").astype(int)

        efiles = [
            p for p in (bids38 / f"sub-{s_id}").rglob("*task-memory_events.tsv")
            if "derivatives" not in str(p).lower() and p.parent.name.lower() == "eeg"
        ]
        assert efiles, f"Missing raw events.tsv for ds003838 sub-{s_id}"
        edf = pd.read_csv(efiles[0], sep="\t", dtype=str)
        label_col = next(
            (c for c in ("value", "trial_type", "description", "marker")
             if c in edf.columns and edf[c].fillna("").str.contains("(last)", regex=False).any()),
            None,
        )
        if label_col is None:
            label_col = next(
                (c for c in edf.columns if edf[c].fillna("").str.contains("(last)", regex=False).any()),
                None,
            )
        assert label_col is not None, f"Could not locate '(last)' EEG marker column in {efiles[0]}"

        ev_rows = []
        g_idx = 0
        for m_name in edf[label_col].fillna("").astype(str):
            if "(last)" in m_name:
                g_idx += 1
                if "memory" in m_name:
                    ev_rows.append({
                        "trial_index": g_idx,
                        "eeg_last_digit_correct": 1 if "correct" in re.findall("[a-z]+", m_name.lower()) else 0,
                    })
        ev_df = pd.DataFrame(ev_rows)

        sub_m = df38[df38["subject_norm"] == s_id]
        m = pd.merge(sub_m, bdf, left_on="trial_index", right_on="trial_int", how="inner")
        m = pd.merge(m, ev_df, on="trial_index", how="inner")
        assert len(m) == len(sub_m), (
            f"ds003838 sub-{s_id} merge mismatch: {len(m)} != {len(sub_m)} (ev_rows={len(ev_df)})"
        )

        for _, r in m.iterrows():
            n_tot += 1
            seq = _parse_digit_tokens(r["sequence"])
            resp = _parse_digit_tokens(r["response"])
            cond = int(float(r["condition_y"]))
            nc_rep = int(float(r["NCorrect"]))
            ps_rep = int(float(r["partialScore"]))
            L = min(len(seq), len(resp), cond)
            pos_matches = sum(1 for k in range(L) if seq[k] == resp[k])
            pref = 0
            for k in range(L):
                if seq[k] == resp[k]:
                    pref += 1
                else:
                    break
            if pref == nc_rep:
                n_ncorr_ok += 1
            if pos_matches == ps_rep:
                n_part_ok += 1
            if abs(float(r["normalized_accuracy"]) - (ps_rep / float(cond))) < 1e-12:
                n_acc_ok += 1
            trig_bits = _parse_digit_tokens(r["triggerCorrect"])
            if trig_bits and int(trig_bits[-1]) == int(r["eeg_last_digit_correct"]):
                n_trig_ok += 1

    assert n_tot == 7008 and n_ncorr_ok == 7008 and n_part_ok == 7008 and n_acc_ok == 7008 and n_trig_ok == 7008, (
        f"ds003838 rescoring mismatch: tot={n_tot}, NCorrect={n_ncorr_ok}, partial={n_part_ok}, acc={n_acc_ok}, trig={n_trig_ok}"
    )
    print(
        f"  [PASS] ds003838 full independent behavioral & EEG-marker audit: "
        f"NCorrect={n_ncorr_ok}/7008, partialScore={n_part_ok}/7008, norm_acc={n_acc_ok}/7008, "
        f"EEG_last_marker==triggerCorrect_last_bit={n_trig_ok}/7008"
    )


def run_raw_smoke_verification(repo_root: Path, bids_root: Path, data_root: Path, workers: int = 4) -> None:
    print("=" * 84)
    print(" UPSTREAM VERIFICATION & 5-DATASET RAW-TO-MASTER SMOKE TEST (v2.1.3-rsos)")
    print("=" * 84)

    smoke_work = repo_root / "raw_work_smoke"
    smoke_derived = smoke_work / "derived_data"
    smoke_work.mkdir(parents=True, exist_ok=True)

    print("\n[1] ALGORITHMIC EQUIVALENCE (SampEn cKDTree vs Reference Pure NumPy)")
    test_sampen_equivalence()

    print("\n[2] FULL 81-SUBJECT SI TABLE S10 CHANNEL STANDARDIZATION AUDIT")
    test_table_s10_full_subjects(repo_root, bids_root, smoke_work)

    print("\n[3] FULL 65-SUBJECT / 7,008-TRIAL ds003838 BEHAVIORAL RE-SCORING AUDIT")
    test_ds003838_behavioral_rescoring(repo_root, bids_root, data_root)

    print("\n[4] ISOLATED 5-DATASET RAW-TO-MASTER SMOKE TEST (raw_work_smoke/)")
    ds_cfg, _ = load_configs(repo_root)

    smoke_subjects = {}
    for ds_name in ["ds003655", "ds003838", "ds005095"]:
        df_lock = load_locked_dataset(ds_name, ds_cfg, repo_root, data_root)
        first_sub = sorted(df_lock["subject"].map(normalize_subject_id).unique())[0]
        smoke_subjects[ds_name] = [first_sub]
    smoke_subjects["ds006040"] = ["006"]                  # Includes recovered run-3 (out-of-task NaNs)
    smoke_subjects["ds008104"] = ["002", "005", "211"]    # Native 64ch + EXG 72->64ch + sub-211 polyphase

    print(f"  Representative subjects: {smoke_subjects}")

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

    print("\n[5] NUMERICAL COMPARISON: REPROCESSED FROM RAW vs LOCKED MASTER CSV")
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

        if not (n_gen == n_ref == n_both):
            failures.append(f"{ds_name} row count mismatch: raw={n_gen}, ref={n_ref}, matched={n_both}")
            print(f"  [FAIL] {ds_name}: raw={n_gen}, ref={n_ref}, matched={n_both}")
            continue

        both = mrg[mrg["_merge"] == "both"]

        if ds_name == "ds008104":
            b211 = both[both["subject_norm"] == "211"]
            assert len(b211) == 160, f"Expected 160 epochs for sub-211, got {len(b211)}"
            for c_meta in ["effort_load", "frustration"]:
                assert (b211[f"{c_meta}_raw"].to_numpy() == b211[f"{c_meta}_ref"].to_numpy()).all(), (
                    f"ds008104 sub-211 {c_meta} mismatch!"
                )
            sub211_parts = []
            sub211_ok = True
            for col in ["spectral_exponent", "lzc", "sampen", "ep_mean_r2", "ep_mean_err"]:
                a2 = b211[f"{col}_raw"].to_numpy(dtype=float)
                b2 = b211[f"{col}_ref"].to_numpy(dtype=float)
                if not (np.isfinite(a2).all() and np.isfinite(b2).all()):
                    raise AssertionError(f"Non-finite feature in ds008104.sub-211.{col}")
                md2 = float(np.max(np.abs(a2 - b2)))
                sub211_parts.append(f"{col}: max|d|={md2:.2e}")
                if md2 > 2e-5:
                    sub211_ok = False
                    failures.append(f"ds008104.sub-211.{col}: max|d|={md2:.3e} > 2e-5")
            print(f"  [{'PASS' if sub211_ok else 'FAIL'}] ds008104 sub-211 polyphase strict check (n=160): " + " | ".join(sub211_parts))

        stat_parts = []
        ds_ok = True
        for col in ["spectral_exponent", "lzc", "sampen", "ep_mean_r2", "ep_mean_err"]:
            a = both[f"{col}_raw"].to_numpy(dtype=float)
            b = both[f"{col}_ref"].to_numpy(dtype=float)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise AssertionError(f"Non-finite feature in {ds_name}.{col}")
            max_abs = float(np.max(np.abs(a - b)))
            corr = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 0 and np.std(b) > 0) else 1.0
            stat_parts.append(f"{col}: max|d|={max_abs:.2e}, r={corr:.6f}")
            if ds_name == "ds006040":
                if max_abs > 2e-5 or corr < 0.999999:
                    ds_ok = False
                    failures.append(f"{ds_name}.{col}: max|d|={max_abs:.3e} > 2e-5")
            else:
                if max_abs > 2e-2 or corr < 0.999:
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
        print(" ALL UPSTREAM & RAW-TO-MASTER SMOKE CHECKS PASSED SUCCESSFULLY.")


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
