#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 07: Temporal Dependence & Standard-Error Robustness (v2.1.0-rsos)
  - SI Table S4: ds003655 4-estimator SE robustness (RS-LMM, Equal-Weight Subject-Slope
                 Cluster Bootstrap, Intercept-Transformed Prais-Winsten AR(1),
                 Subject-Clustered Independence GEE) + Series-Mean Conditional Lag-1 ACF.
  - SI Table S9: ds006040 7-estimator comparison + 4 subset RS-LMM sensitivity analyses
                 (Edge-trimmed, 67 fully finite runs, MAE<=P95, Mean R2>=0.80).
  - SI Section S7.2: ds008104 Full 81-subject vs Native 74-subject (without EXG) subset check.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.common_stats import (
    METRICS,
    compute_conditional_lag1_acf,
    fit_rslmm_audited,
    load_configs,
    load_locked_dataset,
    normalize_subject_id,
    prais_winsten_subject_cluster_ar1,
    zscore_series,
)


def subject_slope_cluster_bootstrap(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    series_key_col: str,
    subject_col: str,
    seed: int,
    n_boot: int,
) -> Dict[str, Any]:
    """
    Equal-weight participant-level cluster bootstrap (deterministic ascending subject order):
      1. Estimate OLS time slope within each series (`subject` or `sub_run`).
      2. Average series-level slopes within each participant so every participant carries equal weight.
      3. Resample N participant slopes with replacement B times using np.random.default_rng(seed).
      4. Report observed mean, bootstrap mean, SD (SE), 2.5-97.5 percentile CI, sign reversals,
         and two-sided empirical p-value `2 * min(mean(boot <= 0), mean(boot >= 0))`.
    """
    series_slopes: Dict[str, List[float]] = {}
    for _, grp in df.groupby(series_key_col, sort=False):
        x = grp[x_col].to_numpy(dtype=float)
        y = grp[y_col].to_numpy(dtype=float)
        if len(x) >= 3 and np.std(x) > 0.0:
            slp = float(np.polyfit(x, y, 1)[0])
            subj = str(grp[subject_col].iloc[0])
            series_slopes.setdefault(subj, []).append(slp)

    subjs = sorted(series_slopes.keys())
    sv = np.array([float(np.mean(series_slopes[s])) for s in subjs], dtype=float)
    n_subj = len(sv)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_subj, size=n_subj)
        boot_means[b] = float(np.mean(sv[idx]))

    n_pos = int(np.sum(boot_means > 0.0))
    n_neg = int(np.sum(boot_means < 0.0))
    sign_reversals = min(n_pos, n_neg)
    p_emp = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))

    return {
        "n_subjects": n_subj,
        "obs_mean": float(np.mean(sv)),
        "coef": float(np.mean(boot_means)),
        "se": float(np.std(boot_means, ddof=1)),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "p_emp": p_emp,
        "sign_reversals": sign_reversals,
    }


def run_ds003655_se_robustness(
    df: pd.DataFrame, an_cfg: Dict[str, Any]
) -> pd.DataFrame:
    seed = int(an_cfg["random_seeds"]["bootstrap_ds003655"])
    n_boot = int(an_cfg["bootstrap"]["n_resamples"])

    work = df.copy()
    work["time_z"] = zscore_series(work["trial_index"])
    rows = []

    for m_label, m_col in METRICS:
        work["yz"] = zscore_series(work[m_col])

        prim = fit_rslmm_audited(
            work, formula="yz ~ time_z", an_cfg=an_cfg,
            group_col="subject", re_formula="~time_z", target_term="time_z",
            is_primary=True, return_model=True,
        )
        rho1 = compute_conditional_lag1_acf(prim["model_fit"].resid, work["subject"])

        boot = subject_slope_cluster_bootstrap(
            work, y_col="yz", x_col="time_z",
            series_key_col="subject", subject_col="subject",
            seed=seed, n_boot=n_boot,
        )

        pw_res = prais_winsten_subject_cluster_ar1(
            work, y_col="yz", x_col="time_z",
            series_key_col="subject", subject_col="subject", rho=rho1,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_gee = smf.gee(
                "yz ~ time_z", groups=work["subject"], data=work,
                cov_struct=sm.cov_struct.Independence(),
            ).fit()

        rows.append({
            "metric": m_label,
            "primary_rslmm_coef": prim["coef"],
            "primary_rslmm_se": prim["se"],
            "bootstrap_obs_mean": boot["obs_mean"],
            "bootstrap_coef": boot["coef"],
            "bootstrap_se": boot["se"],
            "bootstrap_ci_low": boot["ci_low"],
            "bootstrap_ci_high": boot["ci_high"],
            "bootstrap_sign_reversals": boot["sign_reversals"],
            "prais_winsten_ar1_coef": pw_res["coef"],
            "prais_winsten_ar1_se": pw_res["se"],
            "prais_winsten_ar1_p": pw_res["p"],
            "gee_indep_coef": float(m_gee.params["time_z"]),
            "gee_indep_se": float(m_gee.bse["time_z"]),
            "cond_lag1_resid_rho1": rho1,
        })
    return pd.DataFrame(rows)


def run_ds006040_estimator_and_sensitivity(
    df: pd.DataFrame, an_cfg: Dict[str, Any]
) -> pd.DataFrame:
    seed = int(an_cfg["random_seeds"]["bootstrap_ds006040"])
    n_boot = int(an_cfg["bootstrap"]["n_resamples"])
    mae_pct = float(an_cfg["quality_filters"]["mae_percentile"])
    min_r2 = float(an_cfg["quality_filters"]["min_mean_r2"])

    work = df.copy()
    work["sub_run"] = work["subject"].astype(str) + "_run" + work["run_norm"].astype(str)
    work["time_z"] = zscore_series(work["elapsed_time_sec"])
    rows: List[Dict[str, Any]] = []

    for m_label, m_col in METRICS:
        work["yz"] = zscore_series(work[m_col])

        prim = fit_rslmm_audited(
            work, formula="yz ~ time_z + C(run_norm)", an_cfg=an_cfg,
            group_col="subject", re_formula="~time_z", target_term="time_z",
            is_primary=True, return_model=True,
        )
        rho1 = compute_conditional_lag1_acf(prim["model_fit"].resid, work["sub_run"])
        rows.append({
            "category": "estimator", "specification": "1_Primary_RS_LMM", "metric": m_label,
            "n_subjects": int(work["subject"].nunique()), "n_epochs": int(len(work)),
            "coef": prim["coef"], "se": prim["se"], "ci_low": prim["ci_low"], "ci_high": prim["ci_high"],
            "p": prim["p"], "rho_or_diag": rho1, "decision": prim["decision"],
        })

        boot = subject_slope_cluster_bootstrap(
            work, y_col="yz", x_col="time_z",
            series_key_col="sub_run", subject_col="subject",
            seed=seed, n_boot=n_boot,
        )
        rows.append({
            "category": "estimator", "specification": "2_Subject_Cluster_Bootstrap", "metric": m_label,
            "n_subjects": boot["n_subjects"], "n_epochs": int(len(work)),
            "coef": boot["obs_mean"], "se": boot["se"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
            "p": boot["p_emp"], "rho_or_diag": float(boot["sign_reversals"]), "decision": "Bootstrap",
        })

        pw_res = prais_winsten_subject_cluster_ar1(
            work, y_col="yz", x_col="time_z",
            series_key_col="sub_run", subject_col="subject", rho=rho1,
        )
        rows.append({
            "category": "estimator", "specification": "3_Prais_Winsten_AR1", "metric": m_label,
            "n_subjects": pw_res["n_subjects"], "n_epochs": int(len(work)),
            "coef": pw_res["coef"], "se": pw_res["se"], "ci_low": pw_res["ci_low"], "ci_high": pw_res["ci_high"],
            "p": pw_res["p"], "rho_or_diag": rho1, "decision": pw_res["decision"],
        })

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g_ind = smf.gee("yz ~ time_z + C(run_norm)", groups=work["subject"], data=work,
                            cov_struct=sm.cov_struct.Independence()).fit()
        ci = g_ind.conf_int().loc["time_z"]
        rows.append({
            "category": "estimator", "specification": "4_GEE_Indep_26subj", "metric": m_label,
            "n_subjects": 26, "n_epochs": len(work),
            "coef": float(g_ind.params["time_z"]), "se": float(g_ind.bse["time_z"]),
            "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
            "p": float(g_ind.pvalues["time_z"]), "rho_or_diag": 0.0, "decision": "GEE",
        })

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g_ex = smf.gee("yz ~ time_z + C(run_norm)", groups=work["sub_run"], data=work,
                           cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci = g_ex.conf_int().loc["time_z"]
        rows.append({
            "category": "estimator", "specification": "5_GEE_Exch_73runs", "metric": m_label,
            "n_subjects": 26, "n_epochs": len(work),
            "coef": float(g_ex.params["time_z"]), "se": float(g_ex.bse["time_z"]),
            "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
            "p": float(g_ex.pvalues["time_z"]), "rho_or_diag": float(g_ex.cov_struct.dep_params), "decision": "GEE",
        })

        rc_df = work.copy()
        rc_df["yz_rc"] = rc_df["yz"] - rc_df.groupby("sub_run")["yz"].transform("mean")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g_ar1_rc = smf.gee("yz_rc ~ time_z + C(run_norm)", groups=rc_df["sub_run"], data=rc_df,
                               cov_struct=sm.cov_struct.Autoregressive(grid=True)).fit()
        ci = g_ar1_rc.conf_int().loc["time_z"]
        rows.append({
            "category": "estimator", "specification": "6_GEE_AR1_RunCentered_73runs", "metric": m_label,
            "n_subjects": 26, "n_epochs": len(rc_df),
            "coef": float(g_ar1_rc.params["time_z"]), "se": float(g_ar1_rc.bse["time_z"]),
            "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
            "p": float(g_ar1_rc.pvalues["time_z"]), "rho_or_diag": float(g_ar1_rc.cov_struct.dep_params), "decision": "GEE",
        })

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g_ar1_u = smf.gee("yz ~ time_z + C(run_norm)", groups=work["sub_run"], data=work,
                              cov_struct=sm.cov_struct.Autoregressive(grid=True)).fit()
        ci = g_ar1_u.conf_int().loc["time_z"]
        rows.append({
            "category": "estimator", "specification": "7_GEE_AR1_Uncentered_73runs", "metric": m_label,
            "n_subjects": 26, "n_epochs": len(work),
            "coef": float(g_ar1_u.params["time_z"]), "se": float(g_ar1_u.bse["time_z"]),
            "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
            "p": float(g_ar1_u.pvalues["time_z"]), "rho_or_diag": float(g_ar1_u.cov_struct.dep_params), "decision": "GEE",
        })

    mae_cut = float(np.percentile(df["ep_mean_err"].to_numpy(dtype=float), mae_pct))
    subsets = [
        ("Edge_Trimmed_DropFirstLast5s", df[~df["is_edge_epoch"].astype(bool)].copy()),
        ("67_Fully_Finite_Runs", df[~df["is_recovered_run"].astype(bool)].copy()),
        ("QC_MAE_le_P95", df[df["ep_mean_err"] <= mae_cut].copy()),
        ("QC_MeanR2_ge_080", df[df["ep_mean_r2"] >= min_r2].copy()),
    ]
    for s_tag, sub_df in subsets:
        sub_df = sub_df.reset_index(drop=True)
        sub_df["time_z"] = zscore_series(sub_df["elapsed_time_sec"])
        for m_label, m_col in METRICS:
            sub_df["yz"] = zscore_series(sub_df[m_col])
            res = fit_rslmm_audited(
                sub_df, formula="yz ~ time_z + C(run_norm)", an_cfg=an_cfg,
                group_col="subject", re_formula="~time_z", target_term="time_z", is_primary=False,
            )
            rows.append({
                "category": "subset_rslmm", "specification": s_tag, "metric": m_label,
                "n_subjects": int(sub_df["subject"].nunique()), "n_epochs": int(len(sub_df)),
                "coef": res["coef"], "se": res["se"], "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                "p": res["p"], "rho_or_diag": res["grad_linf"], "decision": res["decision"],
            })

    return pd.DataFrame(rows)


def run_ds008104_subset_sensitivity(
    df: pd.DataFrame, exg_subjects: List[str], an_cfg: Dict[str, Any]
) -> pd.DataFrame:
    exg_set = {normalize_subject_id(s) for s in exg_subjects}
    df_copy = df.copy()
    df_copy["sub_norm"] = df_copy["subject"].map(normalize_subject_id)
    sub_native = df_copy[~df_copy["sub_norm"].isin(exg_set)].copy().reset_index(drop=True)
    n_full = int(df_copy["subject"].nunique())
    n_nat = int(sub_native["subject"].nunique())

    rows = []
    for tag, dsub in [(f"Full_{n_full}_Standardized_64ch", df_copy), (f"Native_{n_nat}_Without_EXG", sub_native)]:
        dsub = dsub.copy()
        dsub["time_z"] = zscore_series(dsub["trial_index"])
        for m_label, m_col in METRICS:
            dsub["yz"] = zscore_series(dsub[m_col])
            res = fit_rslmm_audited(
                dsub, formula="yz ~ time_z", an_cfg=an_cfg,
                group_col="subject", re_formula="~time_z", target_term="time_z", is_primary=False,
            )
            rows.append({
                "subset": tag, "metric": m_label,
                "n_subjects": int(dsub["subject"].nunique()), "n_epochs": int(len(dsub)),
                "coef": res["coef"], "se": res["se"], "ci_low": res["ci_low"], "ci_high": res["ci_high"],
                "p": res["p"], "decision": res["decision"],
            })
    return pd.DataFrame(rows)


def run_temporal_robustness(repo_root: Path, data_root: Path) -> None:
    ds_cfg, an_cfg = load_configs(repo_root)
    out_dir = repo_root / "results" / "supplementary"
    out_dir.mkdir(parents=True, exist_ok=True)

    df36 = load_locked_dataset("ds003655", ds_cfg, repo_root, data_root)
    df_s4 = run_ds003655_se_robustness(df36, an_cfg)
    p_s4 = out_dir / "table_s4_ds003655_temporal_se_robustness.csv"
    df_s4.to_csv(p_s4, index=False)
    print(f"[07] Saved SI Table S4  -> {p_s4}")

    df60 = load_locked_dataset("ds006040", ds_cfg, repo_root, data_root)
    df_s9 = run_ds006040_estimator_and_sensitivity(df60, an_cfg)
    p_s9 = out_dir / "table_s9_ds006040_estimator_and_sensitivity.csv"
    df_s9.to_csv(p_s9, index=False)
    print(f"[07] Saved SI Table S9  -> {p_s9}")

    df81 = load_locked_dataset("ds008104", ds_cfg, repo_root, data_root)
    exg_list = ds_cfg["datasets"]["ds008104"]["exg_standardized_subjects"]
    df_81s = run_ds008104_subset_sensitivity(df81, exg_list, an_cfg)
    p_81s = out_dir / "ds008104_subset_sensitivity.csv"
    df_81s.to_csv(p_81s, index=False)
    print(f"[07] Saved ds008104 QC  -> {p_81s}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("."))
    args = parser.parse_args()
    run_temporal_robustness(args.repo_root.resolve(), args.data_root.resolve())
