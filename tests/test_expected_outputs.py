#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Three-Tier Numerical Regression Suite for Consolidated RSOS Pipeline
  - Tier 1: Exact participant, run, epoch, and structural integrity checks + strict Figure 4 no-fallback test
  - Tier 2: Primary 15-test RS-LMM coefficients, SEs, CIs, p-values, ADOPT_PRIMARY status,
            profile diagnostics (grad_linf, hess_max_eig, re_min_eig), and SI tables within tolerance
  - Tier 3: Fixed-seed bootstrap SE / sign-reversal consistency and exploratory block/boundary Holm criteria
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Allow direct execution via `python tests/test_expected_outputs.py`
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
    ("ds005095", "LZC"):    (-0.02839, 0.02373),
    ("ds005095", "SampEn"): (-0.04520, 0.02348),
    ("ds006040", "beta"):   (+0.02916, 0.02090),
    ("ds006040", "LZC"):    (-0.01837, 0.01850),
    ("ds006040", "SampEn"): (+0.00735, 0.02141),
    ("ds008104", "beta"):   (+0.00567, 0.01938),
    ("ds008104", "LZC"):    (-0.02197, 0.01990),
    ("ds008104", "SampEn"): (-0.01779, 0.02080),
}

EXPECTED_COUNTS = {
    "ds003655": (156, 18719),
    "ds003838": (65, 7008),
    "ds005095": (48, 9590),
    "ds006040": (26, 5256),
    "ds008104": (80, 12658),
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

    # ==========================================================================
    # TIER 1: EXACT COUNTS, STRUCTURAL INTEGRITY & STRICT FIGURE 4 NO-FALLBACK
    # ==========================================================================
    print("=" * 80)
    print(" TIER 1: EXACT COUNTS, INTEGRITY & NO-FALLBACK CHECKS")
    print("=" * 80)

    df_t2 = pd.read_csv(res_prim / "table2_dataset_specs_and_fit_quality.csv")
    check(len(df_t2) == 5, f"Table 2 has 5 dataset rows (got {len(df_t2)})")
    check(int(df_t2["n_subjects"].sum()) == 375, f"Total subjects == 375 (got {int(df_t2['n_subjects'].sum())})")
    check(int(df_t2["n_epochs"].sum()) == 53231, f"Total epochs == 53,231 (got {int(df_t2['n_epochs'].sum())})")
    for _, r in df_t2.iterrows():
        exp_n, exp_ep = EXPECTED_COUNTS[r["dataset"]]
        check(int(r["n_subjects"]) == exp_n and int(r["n_epochs"]) == exp_ep,
              f"{r['dataset']}: N={r['n_subjects']} (exp {exp_n}), epochs={r['n_epochs']} (exp {exp_ep})")

    for fname in ["Figure_1.png", "Figure_2.png", "Figure_3.png", "Figure_4.png", "Figure_S1_ParametricRegion.png"]:
        fp = res_figs / fname
        check(fp.exists() and fp.stat().st_size > 20000, f"Figure exists and non-empty: {fname}")

    # Verify Figure 4 strictly raises FileNotFoundError if CSV missing (no hardcoded fallback)
    import importlib
    fig_mod = importlib.import_module("src.10_generate_all_figures")
    raised = False
    try:
        fig_mod.make_figure4(res_prim / "__nonexistent_primary__.csv", res_figs)
    except FileNotFoundError:
        raised = True
    check(raised, "Figure 4 strictly raises FileNotFoundError when primary CSV is missing (no hardcoded fallback)")

    # ==========================================================================
    # TIER 2: PRIMARY 15 TESTS, DIAGNOSTICS & SI TABLES WITHIN TOLERANCE
    # ==========================================================================
    print("\n" + "=" * 80)
    print(" TIER 2: PRIMARY 15 TESTS, CONVERGENCE DIAGNOSTICS & SI TABLES")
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
        max_dc = max(max_dc, dc)
        max_dse = max(max_dse, dse)
        diag_ok = (
            float(r["grad_linf"]) < adm["max_grad_linf"]
            and float(r["hess_max_eig"]) < adm["max_hess_eig"]
            and float(r["re_min_eig"]) >= adm["min_re_eig"]
        )
        check(
            dc <= tol["primary_coef_abs"] and dse <= tol["primary_se_abs"] and diag_ok,
            f"Primary {key}: coef={r['coef']:+.5f} (d={dc:.2e}), se={r['se']:.5f} (d={dse:.2e}), "
            f"grad={r['grad_linf']:.4f}, hess={r['hess_max_eig']:.2f}, re_eig={r['re_min_eig']:.5f}"
        )

    # Check global Holm and BH-FDR significance counts in Table 3
    n_holm_sig = int((df_t3["p_holm_15"] < 0.05).sum())
    n_fdr_sig = int((df_t3["q_fdr_15"] < 0.05).sum())
    check(n_holm_sig == 4, f"Global Holm (M=15) significant count == 4 (got {n_holm_sig})")
    check(n_fdr_sig == 5, f"Global BH-FDR (M=15) significant count == 5 (got {n_fdr_sig})")

    # SI Table S2 (45 quality models: 43 OK, 2 NC)
    df_s2 = pd.read_csv(res_supp / "table_s2_quality_sensitivity_45models.csv")
    check(len(df_s2) == 45, f"Table S2 has 45 models (got {len(df_s2)})")
    n_ok_s2 = int((df_s2["status"] == "OK").sum())
    n_nc_s2 = int((df_s2["status"] == "NC").sum())
    check(n_ok_s2 == 43 and n_nc_s2 == 2, f"Table S2 status split == 43 OK / 2 NC (got {n_ok_s2} OK / {n_nc_s2} NC)")

    # SI Table S3 (12 condition-adjusted models + ds003655 SampEn Powell polishing)
    df_s3 = pd.read_csv(res_supp / "table_s3_condition_adjusted_rs_lmm.csv")
    check(len(df_s3) == 12, f"Table S3 has 12 condition-adjusted rows (got {len(df_s3)})")
    r_36_se = df_s3[(df_s3["dataset"] == "ds003655") & (df_s3["metric"] == "SampEn")].iloc[0]
    check(
        bool(r_36_se["admissible"]) and abs(float(r_36_se["adj_coef"]) - (-0.12524)) <= tol["secondary_coef_abs"],
        f"Table S3 ds003655 SampEn polished: adj_coef={r_36_se['adj_coef']:+.5f}, final_grad={r_36_se['final_grad_linf']:.6f}"
    )

    # Main Table 4 / SI Table S7 (10 beta-controlled models)
    df_t4 = pd.read_csv(res_prim / "table4_and_s7_beta_controlled_rs_lmm.csv")
    check(len(df_t4) == 10, f"Table 4 / S7 has 10 beta-controlled rows (got {len(df_t4)})")
    check((df_t4["decision"] == "Numerically admissible").all(), "All 10 beta-controlled models are Numerically admissible")
    r_36_lzc = df_t4[(df_t4["dataset"] == "ds003655") & (df_t4["metric"] == "LZC")].iloc[0]
    check(abs(float(r_36_lzc["coef_adj"]) - (-0.0414)) <= tol["secondary_coef_abs"],
          f"Table 4 ds003655 LZC beta-controlled coef={r_36_lzc['coef_adj']:+.5f} (exp -0.0414)")

    # SI Table S8 (ds003838 behavioral load-adjusted slope)
    df_s8 = pd.read_csv(res_supp / "table_s8_ds003838_behavioral_integration.csv")
    r_acc = df_s8[df_s8["specification"] == "Time_RSLMM_LoadAdjusted"].iloc[0]
    check(abs(float(r_acc["estimate"]) - 0.0274) <= tol["secondary_coef_abs"],
          f"Table S8 ds003838 load-adjusted accuracy slope={r_acc['estimate']:+.5f} (exp +0.0274)")

    # SI Table S9 (ds006040 subset RS-LMMs all non-significant)
    df_s9 = pd.read_csv(res_supp / "table_s9_ds006040_estimator_and_sensitivity.csv")
    sub_s9 = df_s9[df_s9["category"] == "subset_rslmm"]
    check(len(sub_s9) == 12 and (sub_s9["p"] > 0.05).all(),
          f"Table S9 all 12 ds006040 subset RS-LMMs non-significant (min p={sub_s9['p'].min():.4f})")

    # ==========================================================================
    # TIER 3: BOOTSTRAP & EXPLORATORY BLOCK/BOUNDARY CONSISTENCY
    # ==========================================================================
    print("\n" + "=" * 80)
    print(" TIER 3: FIXED-SEED BOOTSTRAP & EXPLORATORY CONSISTENCY")
    print("=" * 80)

    df_s4 = pd.read_csv(res_supp / "table_s4_ds003655_temporal_se_robustness.csv")
    check((df_s4["bootstrap_sign_reversals"] == 0).all(),
          "Table S4 ds003655 bootstrap has 0 sign reversals across B=1,000 for all 3 metrics")
    for _, r in df_s4.iterrows():
        diff_se = abs(float(r["bootstrap_se"]) - float(r["primary_rslmm_se"]))
        check(diff_se <= tol["bootstrap_se_abs"],
              f"Table S4 ds003655 {r['metric']}: Boot SE={r['bootstrap_se']:.5f} vs RS-LMM SE={r['primary_rslmm_se']:.5f}")

    df_s5 = pd.read_csv(res_supp / "table_s5_ds005095_block_and_boundary.csv")
    fam12 = df_s5[df_s5["status"] == "exploratory_12test_family"]
    check(len(fam12) == 12, f"Table S5 exploratory 12-test family has 12 rows (got {len(fam12)})")
    max_ht = float(fam12["p_holm12_ttest"].max())
    max_hw = float(fam12["p_holm12_wilcoxon"].max())
    check(max_ht < 0.05 and max_hw < 0.05,
          f"Table S5 12-test Holm max p < 0.05 (t-test={max_ht:.5f}, Wilcoxon={max_hw:.5f})")

    b_60 = df_s9[(df_s9["specification"] == "2_Subject_Cluster_Bootstrap") & (df_s9["metric"] == "beta")].iloc[0]
    check(float(b_60["ci_low"]) < 0.0 < float(b_60["ci_high"]),
          f"Table S9 ds006040 beta bootstrap 95% CI spans zero: [{b_60['ci_low']:+.4f}, {b_60['ci_high']:+.4f}]")

    print("\n" + "=" * 80)
    if failures:
        print(f" REGRESSION SUITE FAILED: {len(failures)} check(s) failed.")
        sys.exit(1)
    else:
        print(" ALL 3-TIER REGRESSION CHECKS PASSED SUCCESSFULLY.")
        print(f" (Max primary |delta coef| = {max_dc:.2e}, Max primary |delta SE| = {max_dse:.2e})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT)
    args = parser.parse_args()
    run_all_tests(args.repo_root.resolve())
