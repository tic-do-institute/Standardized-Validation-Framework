#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 08: Exploratory & Post Hoc Covariation / Behavioral Analyses (v2.1.0-rsos)
  - SI Table S5: ds005095 exploratory within-block progression, edge-trimmed sensitivity,
                 boundary-associated reversals (raw & load-residualized), and 12-test Holm correction.
  - Main Table 4 & SI Tables S6-S7:
      * Within-subject correlations (raw & linearly detrended; run-wise detrending concatenated
        within participant for multi-run ds006040) with exact Student-t (df=N-1) Fisher-z 95% CIs.
      * Mundlak beta-controlled RS-LMMs exporting BOTH global-SD and component-SD beta coefficients.
  - SI Table S8: ds003838 behavioral load descriptives, time-on-task RS-LMM, and exploratory
                 participant-wise z-scored OLS time-slope correlations on original trial_index.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as student_t, ttest_1samp, wilcoxon
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from src.common_stats import (
    DATASET_ORDER,
    METRICS,
    fit_rslmm_audited,
    load_configs,
    load_locked_dataset,
    zscore_series,
)


def run_ds005095_block_and_boundary(df: pd.DataFrame, an_cfg: Dict[str, Any]) -> pd.DataFrame:
    seed = int(an_cfg["random_seeds"]["bootstrap_ds005095"])
    n_boot = int(an_cfg["bootstrap"]["n_resamples"])
    rng = np.random.default_rng(seed)

    work = df.copy().sort_values(["subject", "trial_index"]).reset_index(drop=True)
    work["block_id"] = work.groupby("subject")["memory_load"].transform(lambda s: (s != s.shift(1)).cumsum())
    work["wb_idx"] = work.groupby(["subject", "block_id"]).cumcount() + 1
    work["blk_len"] = work.groupby(["subject", "block_id"])["wb_idx"].transform("max")
    work["is_blk_edge3"] = (work["wb_idx"] <= 3) | (work["wb_idx"] > work["blk_len"] - 3)
    work["wb_time_z"] = zscore_series(work["wb_idx"])

    rows: List[Dict[str, Any]] = []
    family_12_idx: List[int] = []

    for m_label, m_col in METRICS:
        work["yz"] = zscore_series(work[m_col])
        m_load = smf.ols("yz ~ C(memory_load)", data=work).fit()
        work["yz_load_resid"] = m_load.resid

        wb_res = fit_rslmm_audited(
            work, formula="yz ~ wb_time_z + C(memory_load) + C(block_id)",
            an_cfg=an_cfg, group_col="subject", re_formula="~wb_time_z",
            target_term="wb_time_z", is_primary=False,
        )
        rows.append({
            "analysis": "Within_Block_RS_LMM", "metric": m_label,
            "n_subjects": int(work["subject"].nunique()), "n_epochs": int(len(work)),
            "estimate": wb_res["coef"], "se": wb_res["se"],
            "ci_low": wb_res["ci_low"], "ci_high": wb_res["ci_high"],
            "p_ttest_or_lmm": wb_res["p"], "p_wilcoxon": np.nan,
            "n_pos": np.nan, "n_neg": np.nan,
            "status": "converged exploratory model" if wb_res["admissible"] else "NC",
        })

        for tag, sub_df in [
            ("Subj_WithinBlock_Full", work),
            ("Subj_WithinBlock_EdgeTrim3", work[~work["is_blk_edge3"]]),
        ]:
            subj_slps = []
            for _, sg in sub_df.groupby("subject"):
                blk_slps = []
                for _, bg in sg.groupby("block_id"):
                    if len(bg) >= 10 and bg["wb_time_z"].std() > 0:
                        blk_slps.append(float(np.polyfit(bg["wb_time_z"], bg["yz"], 1)[0]))
                if blk_slps:
                    subj_slps.append(float(np.mean(blk_slps)))
            sv = np.asarray(subj_slps, dtype=float)
            bm = np.array([np.mean(rng.choice(sv, size=len(sv), replace=True)) for _ in range(n_boot)])
            _, pt = ttest_1samp(sv, 0.0)
            _, pw = wilcoxon(sv)
            family_12_idx.append(len(rows))
            rows.append({
                "analysis": tag, "metric": m_label,
                "n_subjects": len(sv), "n_epochs": int(len(sub_df)),
                "estimate": float(sv.mean()), "se": float(np.std(bm, ddof=1)),
                "ci_low": float(np.percentile(bm, 2.5)), "ci_high": float(np.percentile(bm, 97.5)),
                "p_ttest_or_lmm": float(pt), "p_wilcoxon": float(pw),
                "n_pos": int((sv > 0).sum()), "n_neg": int((sv < 0).sum()),
                "status": "exploratory_12test_family",
            })

        for r_tag, ycol in [
            ("Boundary_Reversal_Raw", "yz"),
            ("Boundary_Reversal_LoadResid", "yz_load_resid"),
        ]:
            subj_deltas = []
            for _, sg in work.groupby("subject"):
                blks = sorted(sg["block_id"].unique())
                deltas = []
                for b_prev, b_next in zip(blks[:-1], blks[1:]):
                    gp = sg[sg["block_id"] == b_prev].sort_values("wb_idx")
                    gn = sg[sg["block_id"] == b_next].sort_values("wb_idx")
                    if len(gp) >= 5 and len(gn) >= 5:
                        deltas.append(float(gn.head(5)[ycol].mean()) - float(gp.tail(5)[ycol].mean()))
                if deltas:
                    subj_deltas.append(float(np.mean(deltas)))
            dv = np.asarray(subj_deltas, dtype=float)
            bm = np.array([np.mean(rng.choice(dv, size=len(dv), replace=True)) for _ in range(n_boot)])
            _, pt = ttest_1samp(dv, 0.0)
            _, pw = wilcoxon(dv)
            family_12_idx.append(len(rows))
            rows.append({
                "analysis": r_tag, "metric": m_label,
                "n_subjects": len(dv), "n_epochs": int(len(work)),
                "estimate": float(dv.mean()), "se": float(np.std(bm, ddof=1)),
                "ci_low": float(np.percentile(bm, 2.5)), "ci_high": float(np.percentile(bm, 97.5)),
                "p_ttest_or_lmm": float(pt), "p_wilcoxon": float(pw),
                "n_pos": int((dv > 0).sum()), "n_neg": int((dv < 0).sum()),
                "status": "exploratory_12test_family",
            })

    out_df = pd.DataFrame(rows)
    out_df["p_holm12_ttest"] = np.nan
    out_df["p_holm12_wilcoxon"] = np.nan
    _, p_ht, _, _ = multipletests(out_df.loc[family_12_idx, "p_ttest_or_lmm"].to_numpy(), alpha=0.05, method="holm")
    _, p_hw, _, _ = multipletests(out_df.loc[family_12_idx, "p_wilcoxon"].to_numpy(), alpha=0.05, method="holm")
    out_df.loc[family_12_idx, "p_holm12_ttest"] = p_ht
    out_df.loc[family_12_idx, "p_holm12_wilcoxon"] = p_hw
    return out_df


def run_beta_complexity_and_mundlak(
    ds_cfg: Dict[str, Any], an_cfg: Dict[str, Any], repo_root: Path, data_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    corr_rows = []
    mundlak_rows = []

    for ds_name in DATASET_ORDER:
        spec = ds_cfg["datasets"][ds_name]
        df = load_locked_dataset(ds_name, ds_cfg, repo_root, data_root)
        time_col = spec["time_col"]
        rhs_extra = " + C(run_norm)" if ds_name == "ds006040" else ""

        work = df.copy()
        work["time_z"] = zscore_series(work[time_col])
        work["beta_z"] = zscore_series(work["spectral_exponent"])
        work["beta_bw"] = work.groupby("subject")["beta_z"].transform("mean")
        work["beta_wi"] = work["beta_z"] - work["beta_bw"]
        sd_beta_wi = float(work["beta_wi"].std(ddof=1))
        sd_beta_bw = float(work["beta_bw"].std(ddof=1))

        subj_means = work.groupby("subject", as_index=False)[["spectral_exponent", "lzc", "sampen"]].mean()

        for m_label, m_col in [("LZC", "lzc"), ("SampEn", "sampen")]:
            z_raw, z_det, weights = [], [], []
            for _, sg in work.groupby("subject"):
                n_i = len(sg)
                if n_i < 4:
                    continue
                b_v = sg["spectral_exponent"].to_numpy(dtype=float)
                y_v = sg[m_col].to_numpy(dtype=float)
                r_raw = float(np.corrcoef(b_v, y_v)[0, 1])

                if ds_name == "ds006040":
                    b_res_parts, y_res_parts = [], []
                    for _, rg in sg.groupby("run_norm", sort=False):
                        t_r = rg[time_col].to_numpy(dtype=float)
                        b_r = rg["spectral_exponent"].to_numpy(dtype=float)
                        y_r = rg[m_col].to_numpy(dtype=float)
                        b_res_parts.append(b_r - np.polyval(np.polyfit(t_r, b_r, 1), t_r))
                        y_res_parts.append(y_r - np.polyval(np.polyfit(t_r, y_r, 1), t_r))
                    b_res = np.concatenate(b_res_parts)
                    y_res = np.concatenate(y_res_parts)
                else:
                    t_v = sg[time_col].to_numpy(dtype=float)
                    b_res = b_v - np.polyval(np.polyfit(t_v, b_v, 1), t_v)
                    y_res = y_v - np.polyval(np.polyfit(t_v, y_v, 1), t_v)

                r_det = float(np.corrcoef(b_res, y_res)[0, 1])
                z_raw.append(np.arctanh(np.clip(r_raw, -0.999999, 0.999999)))
                z_det.append(np.arctanh(np.clip(r_det, -0.999999, 0.999999)))
                weights.append(float(n_i - 3))

            z_raw_a = np.asarray(z_raw, dtype=float)
            z_det_a = np.asarray(z_det, dtype=float)
            w_a = np.asarray(weights, dtype=float)
            n_s = len(z_det_a)

            mz_raw = float(np.mean(z_raw_a))
            mz_det = float(np.mean(z_det_a))
            se_det = float(np.std(z_det_a, ddof=1) / np.sqrt(n_s))
            t_crit = float(student_t.ppf(0.975, df=n_s - 1))
            mz_det_w = float(np.sum(w_a * z_det_a) / np.sum(w_a))

            r_bw, p_bw = pearsonr(subj_means["spectral_exponent"], subj_means[m_col])
            rho_bw, _ = spearmanr(subj_means["spectral_exponent"], subj_means[m_col])

            r_z_det_val = float(np.tanh(mz_det))
            corr_rows.append({
                "dataset": ds_name, "pair": f"beta-{m_label}", "n_subjects": n_s,
                "r_z_raw": float(np.tanh(mz_raw)),
                "r_z_det": r_z_det_val,
                "r_z_det_ci_low": float(np.tanh(mz_det - t_crit * se_det)),
                "r_z_det_ci_high": float(np.tanh(mz_det + t_crit * se_det)),
                "r_z_det_weighted": float(np.tanh(mz_det_w)),
                "r_bw": float(r_bw), "p_bw": float(p_bw), "rho_bw": float(rho_bw),
            })

            work["yz"] = zscore_series(work[m_col])
            unadj = fit_rslmm_audited(
                work, formula=f"yz ~ time_z{rhs_extra}", an_cfg=an_cfg,
                group_col="subject", re_formula="~time_z", target_term="time_z", is_primary=True,
            )
            adj = fit_rslmm_audited(
                work, formula=f"yz ~ time_z + beta_wi + beta_bw{rhs_extra}", an_cfg=an_cfg,
                group_col="subject", re_formula="~time_z", target_term="time_z",
                is_primary=False, return_model=True,
            )
            mf_adj = adj["model_fit"]
            b_wi_raw = float(mf_adj.params["beta_wi"])
            b_bw_raw = float(mf_adj.params["beta_bw"])
            att_pct = (
                float(100.0 * (1.0 - adj["coef"] / unadj["coef"]))
                if abs(unadj["coef"]) > 0.015 and np.sign(adj["coef"]) == np.sign(unadj["coef"])
                else np.nan
            )
            mundlak_rows.append({
                "dataset": ds_name, "metric": m_label,
                "r_z_det": r_z_det_val, "r_bw": float(r_bw),
                "coef_unadj": unadj["coef"], "coef_adj": adj["coef"],
                "se_adj": adj["se"], "ci_low": adj["ci_low"], "ci_high": adj["ci_high"],
                "p_adj": adj["p"],
                "beta_wi_coef_comp_sd": float(b_wi_raw * sd_beta_wi),
                "beta_bw_coef_comp_sd": float(b_bw_raw * sd_beta_bw),
                "beta_wi_coef_global_sd": b_wi_raw,
                "beta_bw_coef_global_sd": b_bw_raw,
                "stat_attenuation_pct": att_pct,
                "decision": adj["decision"],
            })

    df_corr = pd.DataFrame(corr_rows)
    df_mund = pd.DataFrame(mundlak_rows)
    _, df_mund["q_fdr_10"], _, _ = multipletests(df_mund["p_adj"].to_numpy(), alpha=0.05, method="fdr_bh")
    _, df_mund["p_holm_10"], _, _ = multipletests(df_mund["p_adj"].to_numpy(), alpha=0.05, method="holm")
    return df_corr, df_mund


def run_ds003838_behavioral(df: pd.DataFrame, an_cfg: Dict[str, Any]) -> pd.DataFrame:
    work = df.copy().sort_values(["subject", "trial_index"]).reset_index(drop=True)
    work["time_z"] = zscore_series(work["trial_index"])
    work["acc_z"] = zscore_series(work["normalized_accuracy"])

    rows = []
    for cond_val in sorted(work["condition"].unique()):
        sg = work[work["condition"] == cond_val]
        acc = sg["normalized_accuracy"].to_numpy(dtype=float)
        rows.append({
            "category": "Load_Descriptive",
            "specification": f"condition_{int(cond_val)}_digits",
            "n_trials_or_subj": int(len(sg)),
            "estimate": float(np.mean(acc)),
            "sd_or_se": float(np.std(acc, ddof=1)),
            "ci_low": np.nan, "ci_high": np.nan, "p": np.nan,
            "extra": f"full_recall_pct={100.0 * np.mean(acc >= 1.0 - 1e-12):.2f}%",
        })

    for tag, fml in [("Time_RSLMM_Unadjusted", "acc_z ~ time_z"),
                     ("Time_RSLMM_LoadAdjusted", "acc_z ~ time_z + C(condition)")]:
        res = fit_rslmm_audited(
            work, formula=fml, an_cfg=an_cfg,
            group_col="subject", re_formula="~time_z", target_term="time_z", is_primary=False,
        )
        rows.append({
            "category": "Time_RS_LMM", "specification": tag,
            "n_trials_or_subj": int(len(work)),
            "estimate": res["coef"] if res["admissible"] else np.nan,
            "sd_or_se": res["se"] if res["admissible"] else np.nan,
            "ci_low": res["ci_low"] if res["admissible"] else np.nan,
            "ci_high": res["ci_high"] if res["admissible"] else np.nan,
            "p": res["p"] if res["admissible"] else np.nan,
            "extra": f"decision={res['decision']}; grad={res['grad_linf']:.5f}",
        })

    def _within_z(v: np.ndarray) -> np.ndarray:
        sd = float(np.std(v, ddof=1))
        return (v - float(np.mean(v))) / sd if sd > 0.0 else np.zeros_like(v)

    slp_records = []
    for s_id, sg in work.groupby("subject"):
        t_orig = sg["trial_index"].to_numpy(dtype=float)
        slp_records.append({
            "subject": s_id,
            "acc_slope": float(np.polyfit(t_orig, _within_z(sg["normalized_accuracy"].to_numpy(dtype=float)), 1)[0]),
            "beta_slope": float(np.polyfit(t_orig, _within_z(sg["spectral_exponent"].to_numpy(dtype=float)), 1)[0]),
            "lzc_slope": float(np.polyfit(t_orig, _within_z(sg["lzc"].to_numpy(dtype=float)), 1)[0]),
            "sampen_slope": float(np.polyfit(t_orig, _within_z(sg["sampen"].to_numpy(dtype=float)), 1)[0]),
        })
    df_slp = pd.DataFrame(slp_records)
    for m_label, scol in [("beta", "beta_slope"), ("LZC", "lzc_slope"), ("SampEn", "sampen_slope")]:
        r_p, p_p = pearsonr(df_slp["acc_slope"], df_slp[scol])
        rho_s, p_s = spearmanr(df_slp["acc_slope"], df_slp[scol])
        rows.append({
            "category": "EEG_Slope_Corr", "specification": f"Behavior_vs_{m_label}_slope",
            "n_trials_or_subj": int(len(df_slp)),
            "estimate": float(r_p), "sd_or_se": float(rho_s),
            "ci_low": np.nan, "ci_high": np.nan, "p": float(p_p),
            "extra": f"spearman_p={p_s:.4f}",
        })

    return pd.DataFrame(rows)


def run_exploratory_analyses(repo_root: Path, data_root: Path) -> None:
    ds_cfg, an_cfg = load_configs(repo_root)
    out_prim = repo_root / "results" / "primary"
    out_supp = repo_root / "results" / "supplementary"
    out_prim.mkdir(parents=True, exist_ok=True)
    out_supp.mkdir(parents=True, exist_ok=True)

    df50 = load_locked_dataset("ds005095", ds_cfg, repo_root, data_root)
    df_s5 = run_ds005095_block_and_boundary(df50, an_cfg)
    p_s5 = out_supp / "table_s5_ds005095_block_and_boundary.csv"
    df_s5.to_csv(p_s5, index=False)
    print(f"[08] Saved SI Table S5        -> {p_s5}")

    df_s6, df_t4_s7 = run_beta_complexity_and_mundlak(ds_cfg, an_cfg, repo_root, data_root)
    p_s6 = out_supp / "table_s6_beta_complexity_correlations.csv"
    p_t4 = out_prim / "table4_and_s7_beta_controlled_rs_lmm.csv"
    df_s6.to_csv(p_s6, index=False)
    df_t4_s7.to_csv(p_t4, index=False)
    print(f"[08] Saved SI Table S6        -> {p_s6}")
    print(f"[08] Saved Main T4 / SI T-S7  -> {p_t4}")

    df38 = load_locked_dataset("ds003838", ds_cfg, repo_root, data_root)
    df_s8 = run_ds003838_behavioral(df38, an_cfg)
    p_s8 = out_supp / "table_s8_ds003838_behavioral_integration.csv"
    df_s8.to_csv(p_s8, index=False)
    print(f"[08] Saved SI Table S8        -> {p_s8}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--data-root", type=Path, default=Path("."))
    args = parser.parse_args()
    run_exploratory_analyses(args.repo_root.resolve(), args.data_root.resolve())
