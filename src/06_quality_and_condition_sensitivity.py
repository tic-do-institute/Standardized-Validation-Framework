#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 06: Post Hoc Spectral Fit-Quality Sensitivity Matrix (SI Table S2, 45 models)
and Task-Condition Adjusted RS-LMM Sensitivity Analyses (SI Table S3, 4 trial cohorts
+ high-precision Powell re-optimization, GEE, and subject-level OLS for ds003655 SampEn).
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.common_stats import (
    DATASET_ORDER,
    METRICS,
    fit_rslmm_audited,
    fit_rslmm_high_precision_polish,
    load_configs,
    load_locked_dataset,
    zscore_series,
)


def run_quality_and_condition_sensitivity(repo_root: Path, data_root: Path) -> None:
    ds_cfg, an_cfg = load_configs(repo_root)
    out_dir = repo_root / "results" / "supplementary"
    out_dir.mkdir(parents=True, exist_ok=True)

    mae_pct = float(an_cfg["quality_filters"]["mae_percentile"])
    min_r2 = float(an_cfg["quality_filters"]["min_mean_r2"])

    q_rows = []
    cond_rows = []
    sampen_polish_rows = []

    for ds_name in DATASET_ORDER:
        spec = ds_cfg["datasets"][ds_name]
        df = load_locked_dataset(ds_name, ds_cfg, repo_root, data_root)
        time_col = spec["time_col"]
        rhs_base = "time_z + C(run_norm)" if ds_name == "ds006040" else "time_z"
        n_total = len(df)

        # --- Part A: SI Table S2 (45-model quality sensitivity matrix) ---
        mae_cut = float(np.percentile(df["ep_mean_err"].to_numpy(dtype=float), mae_pct))
        subsets = [
            ("1_Unfiltered_AllValid", df, True),
            ("2_MAE_le_P95", df[df["ep_mean_err"] <= mae_cut].copy(), False),
            ("3_MeanR2_ge_080", df[df["ep_mean_r2"] >= min_r2].copy(), False),
        ]

        for m_label, m_col in METRICS:
            for q_tag, sub_df, is_prim in subsets:
                work = sub_df.reset_index(drop=True)
                work["time_z"] = zscore_series(work[time_col])
                work["yz"] = zscore_series(work[m_col])
                res = fit_rslmm_audited(
                    work,
                    formula=f"yz ~ {rhs_base}",
                    an_cfg=an_cfg,
                    group_col="subject",
                    re_formula="~time_z",
                    target_term="time_z",
                    is_primary=is_prim,
                )
                q_rows.append({
                    "dataset": ds_name,
                    "metric": m_label,
                    "quality_condition": q_tag,
                    "n_subjects": int(work["subject"].nunique()),
                    "n_epochs": int(len(work)),
                    "retained_pct": float(100.0 * len(work) / n_total),
                    "coef": res["coef"] if res["admissible"] else np.nan,
                    "se": res["se"] if res["admissible"] else np.nan,
                    "ci_low": res["ci_low"] if res["admissible"] else np.nan,
                    "ci_high": res["ci_high"] if res["admissible"] else np.nan,
                    "p": res["p"] if res["admissible"] else np.nan,
                    "raw_coef": res["coef"],
                    "grad_linf": res["grad_linf"],
                    "hess_max_eig": res["hess_max_eig"],
                    "re_min_eig": res["re_min_eig"],
                    "best_opt": res["best_opt"],
                    "status": "OK" if res["admissible"] else "NC",
                    "decision": res["decision"],
                })

        # --- Part B: SI Table S3 (Task-condition adjusted RS-LMM across 4 trial datasets) ---
        cond_formula = spec.get("condition_formula")
        if cond_formula is not None:
            work = df.copy()
            work["time_z"] = zscore_series(work[time_col])
            for m_label, m_col in METRICS:
                work["yz"] = zscore_series(work[m_col])
                unadj = fit_rslmm_audited(
                    work, formula="yz ~ time_z", an_cfg=an_cfg,
                    group_col="subject", re_formula="~time_z", target_term="time_z", is_primary=True,
                )
                adj_formula = f"yz ~ time_z + {cond_formula}"
                adj = fit_rslmm_audited(
                    work, formula=adj_formula, an_cfg=an_cfg,
                    group_col="subject", re_formula="~time_z", target_term="time_z", is_primary=False,
                )

                note = adj["decision"]
                final_coef = adj["coef"]
                final_se = adj["se"]
                final_ci_lo = adj["ci_low"]
                final_ci_hi = adj["ci_high"]
                final_p = adj["p"]
                final_grad = adj["grad_linf"]
                final_hess = adj["hess_max_eig"]
                final_re = adj["re_min_eig"]
                final_adm = adj["admissible"]

                # High-precision polishing + independent GEE/OLS corroboration if initial pass is NC
                if ds_name == "ds003655" and m_label == "SampEn":
                    best_pol, pol_recs = fit_rslmm_high_precision_polish(
                        work, formula=adj_formula, an_cfg=an_cfg,
                        group_col="subject", re_formula="~time_z", target_term="time_z",
                    )
                    for r in pol_recs:
                        sampen_polish_rows.append({"dataset": ds_name, "metric": m_label, **r})

                    # Independent corroboration: Subject-clustered GEE & Subject-level condition-adjusted OLS
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m_gee = smf.gee(
                            adj_formula, groups=work["subject"], data=work,
                            cov_struct=sm.cov_struct.Independence(),
                        ).fit()
                    ci_g = m_gee.conf_int().loc["time_z"]
                    sampen_polish_rows.append({
                        "dataset": ds_name, "metric": m_label,
                        "stage": "3_Alt_GEE_Independence",
                        "llf": np.nan, "coef": float(m_gee.params["time_z"]),
                        "se": float(m_gee.bse["time_z"]),
                        "ci_low": float(ci_g.iloc[0]), "ci_high": float(ci_g.iloc[1]),
                        "p": float(m_gee.pvalues["time_z"]),
                        "grad_linf": 0.0, "hess_max_eig": np.nan, "re_min_eig": np.nan, "admissible": True,
                    })

                    subj_slps = []
                    for _, sg in work.groupby("subject"):
                        m_s = smf.ols(adj_formula, data=sg).fit()
                        if "time_z" in m_s.params:
                            subj_slps.append(float(m_s.params["time_z"]))
                    sv = np.asarray(subj_slps, dtype=float)
                    rng = np.random.default_rng(int(an_cfg["random_seeds"]["bootstrap_ds003655"]))
                    b_n = int(an_cfg["bootstrap"]["n_resamples"])
                    b_means = np.array([np.mean(rng.choice(sv, size=len(sv), replace=True)) for _ in range(b_n)])
                    _, pt = ttest_1samp(sv, 0.0)
                    _, pw = wilcoxon(sv)
                    sampen_polish_rows.append({
                        "dataset": ds_name, "metric": m_label,
                        "stage": f"4_Alt_Subj_CondOLS_Boot(N={len(sv)},neg={int((sv<0).sum())})",
                        "llf": np.nan, "coef": float(sv.mean()),
                        "se": float(np.std(b_means, ddof=1)),
                        "ci_low": float(np.percentile(b_means, 2.5)),
                        "ci_high": float(np.percentile(b_means, 97.5)),
                        "p": float(pt), "grad_linf": np.nan, "hess_max_eig": np.nan,
                        "re_min_eig": float(pw), "admissible": True,
                    })

                    if best_pol and best_pol.get("admissible", False):
                        final_coef = best_pol["coef"]
                        final_se = best_pol["se"]
                        final_ci_lo = best_pol["ci_low"]
                        final_ci_hi = best_pol["ci_high"]
                        final_p = best_pol["p"]
                        final_grad = best_pol["grad_linf"]
                        final_hess = best_pol["hess_max_eig"]
                        final_re = best_pol["re_min_eig"]
                        final_adm = True
                        note = (
                            f"Initial pass {'OK' if adj['admissible'] else 'NC'} "
                            f"(grad={adj['grad_linf']:.4f}); {best_pol['stage']} satisfies numerical profile criteria"
                        )

                cond_rows.append({
                    "dataset": ds_name,
                    "condition_covariates": cond_formula,
                    "metric": m_label,
                    "n_subjects": int(work["subject"].nunique()),
                    "n_epochs": int(len(work)),
                    "unadj_coef": unadj["coef"],
                    "adj_coef": final_coef,
                    "adj_se": final_se,
                    "adj_ci_low": final_ci_lo,
                    "adj_ci_high": final_ci_hi,
                    "adj_p": final_p,
                    "initial_pass_grad_linf": adj["grad_linf"],
                    "final_grad_linf": final_grad,
                    "final_hess_max_eig": final_hess,
                    "final_re_min_eig": final_re,
                    "admissible": final_adm,
                    "robustness_note": note,
                })

    p_s2 = out_dir / "table_s2_quality_sensitivity_45models.csv"
    p_s3 = out_dir / "table_s3_condition_adjusted_rs_lmm.csv"
    p_s3_pol = out_dir / "table_s3b_ds003655_sampen_polishing_and_alternatives.csv"

    pd.DataFrame(q_rows).to_csv(p_s2, index=False)
    pd.DataFrame(cond_rows).to_csv(p_s3, index=False)
    pd.DataFrame(sampen_polish_rows).to_csv(p_s3_pol, index=False)

    print(f"[06] Saved SI Table S2  -> {p_s2}")
    print(f"[06] Saved SI Table S3  -> {p_s3}")
    print(f"[06] Saved SI Table S3b -> {p_s3_pol}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("."))
    args = parser.parse_args()
    run_quality_and_condition_sensitivity(args.repo_root.resolve(), args.data_root.resolve())
