#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 04: Master Matrix Assembly & ds003838 BIDS Behavioral Integration.
  - Converts Module 03 extracted feature tables into the exact canonical column schema
    required by Modules 05-10 (`--mode from-derived` and `--mode from-raw` share identical downstream code).
  - For ds003838, integrates OpenNeuro BIDS `*task-memory_beh.tsv` (`condition`, `partialScore`,
    `NCorrect`, `normalized_accuracy`) via strict inner join on `(subject, trial_index)` and
    writes a behavioral verification manifest (`ds003838_behavior_bids_audit.csv`).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.common_stats import DATASET_ORDER, load_configs, normalize_subject_id


CANONICAL_COLUMNS: Dict[str, List[str]] = {
    "ds003655": [
        "subject", "trial_index", "memory_load", "manipulation",
        "lzc", "sampen", "spectral_exponent", "ep_mean_r2", "ep_mean_err",
    ],
    "ds003838": [
        "subject", "trial_index", "condition", "normalized_accuracy",
        "lzc", "sampen", "spectral_exponent", "ep_mean_r2", "ep_mean_err",
    ],
    "ds005095": [
        "subject", "trial_index", "memory_load",
        "lzc", "sampen", "spectral_exponent", "ep_mean_r2", "ep_mean_err",
    ],
    "ds006040": [
        "subject", "run_norm", "is_recovered_run", "epoch_index", "n_epochs_in_run",
        "is_edge_epoch", "elapsed_time_sec", "spectral_exponent",
        "ep_mean_r2", "ep_mean_err", "lzc", "sampen",
    ],
    "ds008104": [
        "subject", "trial_index", "effort_load", "frustration",
        "lzc", "sampen", "spectral_exponent", "ep_mean_r2", "ep_mean_err",
    ],
}


def _no_deriv(p: Path) -> bool:
    return not any(part.lower().startswith("derivatives") for part in p.parts)


def _merge_ds003838_behavior(
    df_feat: pd.DataFrame,
    bids_ds38_dir: Path,
    manifest_dir: Path,
    is_subset: bool = False,
) -> pd.DataFrame:
    valid_subjs = set(df_feat["subject"].unique())
    beh_rows = []
    for bp in sorted(bids_ds38_dir.rglob("*task-memory_beh.tsv")):
        if not _no_deriv(bp):
            continue
        s_id = normalize_subject_id(bp.name.split("_")[0])
        if s_id not in valid_subjs:
            continue
        bdf = pd.read_csv(bp, sep="\t")
        if not {"condition", "trial", "partialScore"}.issubset(bdf.columns):
            continue
        for _, r in bdf.iterrows():
            tv = pd.to_numeric(r.get("trial", np.nan), errors="coerce")
            if pd.isna(tv):
                continue
            cond = int(float(r["condition"]))
            pscr = float(pd.to_numeric(r["partialScore"], errors="coerce"))
            ncorr = float(pd.to_numeric(r.get("NCorrect", np.nan), errors="coerce"))
            beh_rows.append({
                "subject": s_id,
                "trial_index": int(tv),
                "condition": cond,
                "normalized_accuracy": float(pscr / cond) if cond > 0 else np.nan,
                "prefix_accuracy": float(ncorr / cond) if (cond > 0 and np.isfinite(ncorr)) else np.nan,
                "full_recall": float(pscr == cond) if cond > 0 else np.nan,
            })

    df_beh = pd.DataFrame(beh_rows).drop_duplicates(subset=["subject", "trial_index"])
    merged = pd.merge(df_beh, df_feat, on=["subject", "trial_index"], how="inner")

    # Save behavioral verification manifest (includes Prefix accuracy & full recall for Table S8)
    audit_rows = []
    for cond_v, g in merged.groupby("condition"):
        audit_rows.append({
            "condition_digits": int(cond_v),
            "n_trials": int(len(g)),
            "partial_acc_mean": round(float(g["normalized_accuracy"].mean()), 4),
            "partial_acc_sd": round(float(g["normalized_accuracy"].std(ddof=1)), 4),
            "prefix_acc_mean": round(float(g["prefix_accuracy"].mean()), 4),
            "full_recall_pct": round(float(100.0 * g["full_recall"].mean()), 2),
        })
    manifest_dir.mkdir(parents=True, exist_ok=True)
    aud_name = "ds003838_behavior_bids_audit_subset.csv" if is_subset else "ds003838_behavior_bids_audit.csv"
    pd.DataFrame(audit_rows).to_csv(manifest_dir / aud_name, index=False)
    print(f"[04][ds003838] Saved BIDS behavioral audit -> {manifest_dir / aud_name}")
    return merged


def run_build_master_matrices(
    repo_root: Path,
    bids_root: Path,
    raw_work_dir: Path,
    derived_out_dir: Optional[Path] = None,
    datasets: Optional[List[str]] = None,
    is_subset: bool = False,
) -> Dict[str, Path]:
    ds_cfg, _ = load_configs(repo_root)
    target_ds = datasets if datasets else DATASET_ORDER
    out_dir = derived_out_dir if derived_out_dir is not None else (repo_root / "derived_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = repo_root / "manifests"

    written: Dict[str, Path] = {}
    for ds_name in target_ds:
        spec = ds_cfg["datasets"][ds_name]
        feat_csv = raw_work_dir / ds_name / f"{ds_name}_extracted_features.csv"
        if not feat_csv.exists():
            raise FileNotFoundError(f"Missing Module 03 feature CSV: {feat_csv}")

        df = pd.read_csv(feat_csv)
        df["subject"] = df["subject"].map(normalize_subject_id)

        if ds_name == "ds006040":
            df["run_norm"] = df["run_norm"].astype(str).str.strip()
            df["epoch_index"] = pd.to_numeric(df["epoch_index"], errors="raise").astype(int)
            df = df.drop_duplicates(subset=["subject", "run_norm", "epoch_index"])
            df = df.sort_values(["subject", "run_norm", "epoch_index"]).reset_index(drop=True)
        else:
            df["trial_index"] = pd.to_numeric(df["trial_index"], errors="raise").astype(int)
            df = df.drop_duplicates(subset=["subject", "trial_index"])
            if ds_name == "ds003838":
                df = _merge_ds003838_behavior(df, bids_root / "ds003838", manifest_dir, is_subset=is_subset)
            df = df.sort_values(["subject", "trial_index"]).reset_index(drop=True)

        cols = CANONICAL_COLUMNS[ds_name]
        df = df[cols].copy()

        out_name = Path(spec["derived_csv"]).name
        out_path = out_dir / out_name
        df.to_csv(out_path, index=False)
        written[ds_name] = out_path
        print(
            f"[04][{ds_name}] Built master CSV: N={df['subject'].nunique()}, "
            f"epochs={len(df)} -> {out_path}"
        )

    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--raw-work-dir", type=Path, default=Path("raw_work"))
    parser.add_argument("--derived-out-dir", type=Path, default=None)
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()
    run_build_master_matrices(
        args.repo_root.resolve(), args.bids_root.resolve(), args.raw_work_dir.resolve(),
        derived_out_dir=args.derived_out_dir.resolve() if args.derived_out_dir else None,
        datasets=args.datasets,
    )
