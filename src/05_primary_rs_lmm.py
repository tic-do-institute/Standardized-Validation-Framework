#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 05: Dataset Specifications, Spectral Fit-Quality Summaries (Main Table 2),
and Primary 15-Test Correlated Random-Slope LMM Family (Main Table 3).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.common_stats import (
    DATASET_ORDER,
    METRICS,
    fit_rslmm_audited,
    load_configs,
    load_locked_dataset,
    zscore_series,
)


def run_primary_analysis(repo_root: Path, data_root: Path) -> None:
    ds_cfg, an_cfg = load_configs(repo_root)
    out_dir = repo_root / "results" / "primary"
    out_dir.mkdir(parents=True, exist_ok=True)

    spec_rows = []
    prim_rows = []

    for ds_name in DATASET_ORDER:
        spec = ds_cfg["datasets"][ds_name]
        df = load_locked_dataset(ds_name, ds_cfg, repo_root, data_root)
        time_col = spec["time_col"]

        ep_per_subj = df.groupby("subject").size()
        r2 = df["ep_mean_r2"].to_numpy(dtype=float)
        mae = df["ep_mean_err"].to_numpy(dtype=float)

        spec_rows.append({
            "dataset": ds_name,
            "paradigm": spec["paradigm"],
            "n_subjects": int(df["subject"].nunique()),
            "n_epochs": int(len(df)),
            "ep_per_subj_median": float(np.median(ep_per_subj)),
            "ep_per_subj_min": int(ep_per_subj.min()),
            "ep_per_subj_max": int(ep_per_subj.max()),
            "n_channels": int(spec["n_channels"]),
            "epoch_window": spec["epoch_window"],
            "r2_median": float(np.median(r2)),
            "r2_q25": float(np.percentile(r2, 25)),
            "r2_q75": float(np.percentile(r2, 75)),
            "r2_ge_080_pct": float(100.0 * np.mean(r2 >= 0.80)),
            "mae_median": float(np.median(mae)),
            "mae_q25": float(np.percentile(mae, 25)),
            "mae_q75": float(np.percentile(mae, 75)),
        })

        work = df.copy()
        work["time_z"] = zscore_series(work[time_col])
        rhs = "time_z + C(run_norm)" if ds_name == "ds006040" else "time_z"

        for m_label, m_col in METRICS:
            work["yz"] = zscore_series(work[m_col])
            res = fit_rslmm_audited(
                work,
                formula=f"yz ~ {rhs}",
                an_cfg=an_cfg,
                group_col="subject",
                re_formula="~time_z",
                target_term="time_z",
                is_primary=True,
            )
            prim_rows.append({
                "dataset": ds_name,
                "metric": m_label,
                "n_subjects": int(work["subject"].nunique()),
                "n_epochs": int(len(work)),
                "coef": res["coef"],
                "se": res["se"],
                "ci_low": res["ci_low"],
                "ci_high": res["ci_high"],
                "p_unadj": res["p"],
                "llf": res["llf"],
                "grad_linf": res["grad_linf"],
                "hess_max_eig": res["hess_max_eig"],
                "re_min_eig": res["re_min_eig"],
                "best_opt": res["best_opt"],
                "decision": res["decision"],
            })

    df_specs = pd.DataFrame(spec_rows)
    df_prim = pd.DataFrame(prim_rows)

    # Multiple-comparison corrections across the 15 primary tests
    # 1) Within-dataset Holm-Bonferroni (m = 3)
    df_prim["p_holm_3"] = np.nan
    for ds_name in DATASET_ORDER:
        mask = df_prim["dataset"] == ds_name
        _, p_h3, _, _ = multipletests(df_prim.loc[mask, "p_unadj"].to_numpy(), alpha=0.05, method="holm")
        df_prim.loc[mask, "p_holm_3"] = p_h3

    # 2) Global Benjamini-Hochberg FDR (M = 15) and Global Holm-Bonferroni (M = 15)
    p_all = df_prim["p_unadj"].to_numpy()
    _, df_prim["q_fdr_15"], _, _ = multipletests(p_all, alpha=0.05, method="fdr_bh")
    _, df_prim["p_holm_15"], _, _ = multipletests(p_all, alpha=0.05, method="holm")

    p_specs = out_dir / "table2_dataset_specs_and_fit_quality.csv"
    p_prim = out_dir / "table3_primary_rs_lmm_15tests.csv"
    df_specs.to_csv(p_specs, index=False)
    df_prim.to_csv(p_prim, index=False)

    print(f"[05] Saved Main Table 2 -> {p_specs}")
    print(f"[05] Saved Main Table 3 -> {p_prim}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("."))
    args = parser.parse_args()
    run_primary_analysis(args.repo_root.resolve(), args.data_root.resolve())
