#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Single-Pass Manuscript & SI Synchronization Dump (v2.1.0-rsos)
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
P = REPO / "results" / "primary"
S = REPO / "results" / "supplementary"

tables = {
    "Table_2": P / "table2_dataset_specs_and_fit_quality.csv",
    "Table_3": P / "table3_primary_rs_lmm_15tests.csv",
    "Table_4_and_S7": P / "table4_and_s7_beta_controlled_rs_lmm.csv",
    "Table_S2": S / "table_s2_quality_sensitivity_45models.csv",
    "Table_S3": S / "table_s3_condition_adjusted_rs_lmm.csv",
    "Table_S4": S / "table_s4_ds003655_temporal_se_robustness.csv",
    "Table_S5": S / "table_s5_ds005095_block_and_boundary.csv",
    "Table_S6": S / "table_s6_beta_complexity_correlations.csv",
    "Table_S8": S / "table_s8_ds003838_behavioral_integration.csv",
    "Table_S9": S / "table_s9_ds006040_estimator_and_sensitivity.csv",
    "ds008104_subset": S / "ds008104_subset_sensitivity.csv",
}

summary = {name: pd.read_csv(path).to_dict(orient="records") for name, path in tables.items()}
out_json = REPO / "results" / "manuscript_sync_dump_v21.json"
out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"[EXPORT] Wrote complete single-pass table dump -> {out_json} ({out_json.stat().st_size:,} bytes)")

print("\n--- TABLE 2 (ALL 5 DATASETS; N=376, 53,391 EPOCHS) ---")
t2 = pd.read_csv(tables["Table_2"])
print(t2[["dataset", "n_subjects", "n_epochs", "r2_median", "r2_ge_080_pct", "mae_median"]].to_string(index=False))

print("\n--- TABLE 3 (ALL 15 PRIMARY MODELS) ---")
t3 = pd.read_csv(tables["Table_3"])
print(t3[["dataset", "metric", "coef", "se", "ci_low", "ci_high", "p_unadj", "p_holm_3", "q_fdr_15", "p_holm_15"]].to_string(index=False))

print("\n--- TABLE S4 (ds003655) ---")
print(pd.read_csv(tables["Table_S4"])[["metric", "primary_rslmm_se", "bootstrap_se", "prais_winsten_ar1_se", "gee_indep_se", "cond_lag1_resid_rho1"]].to_string(index=False))

print("\n--- TABLE S9 (ds006040 ESTIMATORS) ---")
s9 = pd.read_csv(tables["Table_S9"])
print(s9[s9["category"] == "estimator"][["specification", "metric", "coef", "se", "ci_low", "ci_high", "p", "rho_or_diag"]].to_string(index=False))
