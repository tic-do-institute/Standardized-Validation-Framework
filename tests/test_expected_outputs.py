#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Three-Tier Numerical Regression & Unit-Test Suite (v2.1.3-rsos)
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DEFAULT))

from src.common_stats import load_configs

EXPECTED_PRIMARY_15 = {
    ("ds003655", "beta"):   (+0.10606, 0.01477),
    ("ds003655", "LZC"):    (-0.11994, 0.01497),
    ("ds003655", "SampEn"): (-0.12474, 0.01493),
    ("ds003838", "beta"):   (+0.04359, 0.02584),
    ("ds003838", "LZC"):    (-0.06634, 0.02519),
    ("ds003838", "SampEn"): (-0.08753, 0.02450),
    ("ds005095", "beta"):   (+0.02556, 0.02416),
    ("ds005095", "LZC"):    (-0.02839, 0.02372),
    ("ds005095", "SampEn"): (-0.04520, 0.02348),
    ("ds006040", "beta"):   (+0.02915, 0.02089),
    ("ds006040", "LZC"):    (-0.01836, 0.01848),
    ("ds006040", "SampEn"): (+0.00735, 0.02141),
    ("ds008104", "beta"):   (+0.00451, 0.01925),
    ("ds008104", "LZC"):    (-0.02147, 0.01975),
    ("ds008104", "SampEn"): (-0.01700, 0.02066),
}

EXPECTED_COUNTS = {
    "ds003655": (156, 18719),
    "ds003838": (65, 7008),
    "ds005095": (48, 9590),
    "ds006040": (26, 5256),
    "ds008104": (81, 12818),
}


def run_all_tests(repo_root: Path) -> None:
    ds_cfg, an_cfg = load_configs(repo_root)
    tol = an_cfg["regression_tolerances"]
    adm = an_cfg["mixedlm"]["admissibility"]

    res_prim = repo_root / "results" / "primary"
    res_supp = repo_root / "results" / "supplementary"
    res_figs = repo_root / "results" / "figures"

    failures = []

    def check(cond: bool, msg: str) -> None:
        if cond:
            print(f"  [PASS] {msg}")
        else:
            print(f"  [FAIL] {msg}")
            failures.append(msg)

    print("=" * 80)
    print(" TIER 1: EXACT COUNTS, INTEGRITY, NO-FALLBACK & ALGORITHM UNIT TESTS")
    print("=" * 80)

    df_t2 = pd.read_csv(res_prim / "table2_dataset_specs_and_fit_quality.csv")
    check(len(df_t2) == 5, f"Table 2 has 5 dataset rows (got {len(df_t2)})")
    p36 = str(df_t2.loc[df_t2["dataset"] == "ds003655", "paradigm"].iloc[0])
    check(p36 == "Verbal WM (Primary)", f"ds003655 paradigm == 'Verbal WM (Primary)' (got {p36!r})")
    check(int(df_t2["n_subjects"].sum()) == 376, f"Total subjects == 376 (got {int(df_t2['n_subjects'].sum())})")
    check(int(df_t2["n_epochs"].sum()) == 53391, f"Total epochs == 53,391 (got {int(df_t2['n_epochs'].sum())})")
    for _, r in df_t2.iterrows():
        exp_n, exp_ep = EXPECTED_COUNTS[r["dataset"]]
        check(int(r["n_subjects"]) == exp_n and int(r["n_epochs"]) == exp_ep,
              f"{r['dataset']}: N={r['n_subjects']} (exp {exp_n}), epochs={r['n_epochs']} (exp {exp_ep})")

    for fname in ["Figure_1.png", "Figure_2.png", "Figure_3.png", "Figure_4.png", "Figure_S1_ParametricRegion.png"]:
        fp = res_figs / fname
        check(fp.exists() and fp.stat().st_size > 20000, f"Figure exists and non-empty: {fname}")

    fig_mod = importlib.import_module("src.10_generate_all_figures")
    raised = False
    try:
        fig_mod.make_figure4(res_prim / "__nonexistent_primary__.csv", res_figs)
    except FileNotFoundError:
        raised = True
    check(raised, "Figure 4 strictly raises FileNotFoundError when primary CSV is missing")

    m03 = importlib.import_module("src.03_extract_eeg_features")
    const_sig = np.zeros(64, dtype=float)
    alt_sig = np.array([0.0, 1.0] * 32, dtype=float)
    check(abs(m03.lzc_pure(const_sig) - (1.0 * np.log2(64) / 64)) < 1e-12,
          "LZC constant sequence unit check (c=1, strict > median convention)")
    check(m03.lzc_pure(alt_sig) > m03.lzc_pure(const_sig), "LZC alternating > constant sequence")
    rng = np.random.default_rng(12345)
    s_test = rng.normal(size=250)
    check(abs(m03.sampen_pure(s_test) - m03.sampen_kdtree_exact(s_test)) < 1e-14,
          "SampEn exact cKDTree == pure NumPy (<1e-14)")

    print("\n" + "=" * 80)
    print(" TIER 2: PRIMARY 15 TESTS, DIAGNOSTICS & ALIGNED SI TABLES")
    print("=" * 80)

    df_t3 = pd.read_csv(res_prim / "table3_primary_rs_lmm_15tests.csv")
    check(len(df_t3) == 15, f"Table 3 has 15 primary test rows (got {len(df_t3)})")
    check((df_t3["decision"] == "ADOPT_PRIMARY").all(), "All 15 primary models classified ADOPT_PRIMARY")

    max_dc, max_dse = 0.0, 0.0
    for _, r in df_t3.iterrows():
        key = (r["dataset"], r["metric"])
        exp_c, exp_se = EXPECTED_PRIMARY_15[key]
        dc = abs(float(r["coef"]) - exp_c)
        dse = abs(float(r["se"]) - exp_se)
        max_dc, max_dse = max(max_dc, dc), max(max_dse, dse)
        diag_ok = (
            float(r["grad_linf"]) < adm["max_grad_linf"]
            and float(r["hess_max_eig"]) < adm["max_hess_eig"]
            and float(r["re_min_eig"]) >= adm["min_re_eig"]
        )
        check(dc <= tol["primary_coef_abs"] and dse <= tol["primary_se_abs"] and diag_ok,
              f"Primary {key}: coef={r['coef']:+.5f}, se={r['se']:.5f}, grad={r['grad_linf']:.4f}")

    check(int((df_t3["p_holm_15"] < 0.05).sum()) == 4, "Global Holm (M=15) significant count == 4")
    check(int((df_t3["q_fdr_15"] < 0.05).sum()) == 5, "Global BH-FDR (M=15) significant count == 5")

    df_s4 = pd.read_csv(res_supp / "table_s4_ds003655_temporal_se_robustness.csv").set_index("metric")
    check(abs(float(df_s4.loc["beta", "cond_lag1_resid_rho1"]) - 0.2214) < 5e-4,
          f"Table S4 ds003655 beta cluster-mean rho1={df_s4.loc['beta', 'cond_lag1_resid_rho1']:.4f} (exp 0.2214)")
    check(abs(float(df_s4.loc["beta", "prais_winsten_ar1_se"]) - 0.01474) < 5e-5,
          f"Table S4 ds003655 beta PW SE={df_s4.loc['beta', 'prais_winsten_ar1_se']:.5f} (exp 0.01474)")

    df_s6 = pd.read_csv(res_supp / "table_s6_beta_complexity_correlations.csv")
    r60_lzc = df_s6[(df_s6["dataset"] == "ds006040") & (df_s6["pair"] == "beta-LZC")].iloc[0]
    check(abs(float(r60_lzc["r_z_det"]) - (-0.6794)) < 5e-4,
          f"Table S6 ds006040 beta-LZC run-detrended r_z={r60_lzc['r_z_det']:.4f} (exp -0.6794)")
    check(abs(float(r60_lzc["r_z_det_ci_low"]) - (-0.7186)) < 5e-4,
          f"Table S6 ds006040 beta-LZC t-CI low={r60_lzc['r_z_det_ci_low']:.4f} (exp -0.7186)")

    df_t4 = pd.read_csv(res_prim / "table4_and_s7_beta_controlled_rs_lmm.csv")
    r36_lzc = df_t4[(df_t4["dataset"] == "ds003655") & (df_t4["metric"] == "LZC")].iloc[0]
    check(abs(float(r36_lzc["beta_wi_coef_comp_sd"]) - (-0.4116)) < 5e-4,
          f"Table S7 ds003655 LZC beta_wi (comp SD)={r36_lzc['beta_wi_coef_comp_sd']:.4f} (exp -0.4116)")

    df_s8 = pd.read_csv(res_supp / "table_s8_ds003838_behavioral_integration.csv")
    r_bcorr = df_s8[df_s8["specification"] == "Behavior_vs_beta_slope"].iloc[0]
    check(abs(float(r_bcorr["estimate"]) - 0.1476) < 5e-4,
          f"Table S8 ds003838 behavior-vs-beta r={r_bcorr['estimate']:+.4f} (exp +0.1476)")

    df_s9 = pd.read_csv(res_supp / "table_s9_ds006040_estimator_and_sensitivity.csv")
    r60_prim_b = df_s9[(df_s9["specification"] == "1_Primary_RS_LMM") & (df_s9["metric"] == "beta")].iloc[0]
    r60_pw_b = df_s9[(df_s9["specification"] == "3_Prais_Winsten_AR1") & (df_s9["metric"] == "beta")].iloc[0]
    check(abs(float(r60_prim_b["rho_or_diag"]) - 0.0809) < 5e-4,
          f"Table S9 ds006040 beta series-mean rho1={r60_prim_b['rho_or_diag']:.4f} (exp 0.0809)")
    check(abs(float(r60_pw_b["coef"]) - 0.0287) < 5e-4 and abs(float(r60_pw_b["p"]) - 0.1759) < 1e-3,
          f"Table S9 ds006040 beta PW coef={r60_pw_b['coef']:+.4f}, p={r60_pw_b['p']:.4f} (exp +0.0287, 0.1759)")

    df_s10 = pd.read_csv(res_supp / "table_s10_ds008104_channel_standardization.csv")
    check(len(df_s10) == 81 and int(df_s10["exact_64ch_order_match"].sum()) == 81,
          f"Table S10 ds008104 81/81 exact 64ch match (got {len(df_s10)})")

    print("\n" + "=" * 80)
    print(" TIER 3: BOOTSTRAP & EXPLORATORY CONSISTENCY")
    print("=" * 80)
    check((df_s4["bootstrap_sign_reversals"] == 0).all(), "Table S4 ds003655 bootstrap 0 sign reversals")
    df_s5 = pd.read_csv(res_supp / "table_s5_ds005095_block_and_boundary.csv")
    fam12 = df_s5[df_s5["status"] == "exploratory_12test_family"]
    check(len(fam12) == 12 and float(fam12["p_holm12_ttest"].max()) < 0.05 and float(fam12["p_holm12_wilcoxon"].max()) < 0.05,
          f"Table S5 12-test Holm all < 0.05 (max t={fam12['p_holm12_ttest'].max():.5f}, W={fam12['p_holm12_wilcoxon'].max():.5f})")
    b60 = df_s9[(df_s9["specification"] == "2_Subject_Cluster_Bootstrap") & (df_s9["metric"] == "beta")].iloc[0]
    check(float(b60["ci_low"]) < 0.0 < float(b60["ci_high"]),
          f"Table S9 ds006040 beta bootstrap 95% CI spans zero: [{b60['ci_low']:+.4f}, {b60['ci_high']:+.4f}], p={b60['p']:.4f}")

    print("\n" + "=" * 80)
    if failures:
        print(f" REGRESSION SUITE FAILED: {len(failures)} check(s) failed.")
        sys.exit(1)
    else:
        print(" ALL 3-TIER REGRESSION & ALIGNMENT CHECKS PASSED SUCCESSFULLY.")
        print(f" (Max primary |delta coef| = {max_dc:.2e}, Max primary |delta SE| = {max_dse:.2e})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    args = parser.parse_args()
    run_all_tests(args.repo_root.resolve())
