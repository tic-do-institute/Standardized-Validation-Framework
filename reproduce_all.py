#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Authoritative Single-Entry Reproduction Script for:
  "Asymptotic Compression of Regulatory Responsiveness under Information-Metabolic Constraints"

Execution modes:
  --mode from-derived (default):
      Reproduces Main Tables 2-4, SI Tables S2-S9, ds008104 74-subject native subset QC check,
      and Publication Figures 1-4 & S1 from the 5 locked epoch-level derived CSVs.
  --mode from-raw:
      End-to-end reproduction starting from raw OpenNeuro BIDS EEG datasets (Modules 01-04),
      writing canonical derived CSVs into `derived_data/` and running Modules 05-10 identically.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce all RSOS statistical tables, sensitivity analyses, and figures."
    )
    parser.add_argument(
        "--mode",
        choices=["from-derived", "from-raw"],
        default="from-derived",
        help="Pipeline entry point (default: from-derived).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT,
        help="Root directory containing derived master CSV folders (used in from-derived mode).",
    )
    parser.add_argument(
        "--bids-root",
        type=Path,
        default=None,
        help="Root directory containing OpenNeuro BIDS datasets (required for --mode from-raw, e.g., D:\\Openneuro).",
    )
    parser.add_argument(
        "--raw-work-dir",
        type=Path,
        default=REPO_ROOT / "raw_work",
        help="Working directory for intermediate epoched FIF and feature files in from-raw mode.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional subset of datasets for from-raw preprocessing (e.g., ds006040 ds008104).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker count for complexity extraction in from-raw mode (default: 4).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute intermediate epoched FIF and feature files in from-raw mode.",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Execute the 3-tier numerical regression test suite after generation.",
    )
    args = parser.parse_args()

    t0 = time.time()
    data_root = args.data_root.resolve()

    print("=" * 84)
    print(f" RSOS CONSOLIDATED REPRODUCIBILITY PIPELINE (mode = {args.mode})")
    print(f" repo_root = {REPO_ROOT}")
    print(f" data_root = {data_root}")
    if args.mode == "from-raw":
        print(f" bids_root = {args.bids_root}")
        print(f" raw_work  = {args.raw_work_dir.resolve()}")
    print("=" * 84)

    if args.mode == "from-raw":
        if args.bids_root is None:
            raise ValueError("--bids-root is required when running with --mode from-raw.")
        bids_root = args.bids_root.resolve()
        raw_work = args.raw_work_dir.resolve()
        raw_work.mkdir(parents=True, exist_ok=True)

        m01 = importlib.import_module("src.01_load_and_validate_bids")
        m02 = importlib.import_module("src.02_preprocess_and_epoch")
        m03 = importlib.import_module("src.03_extract_eeg_features")
        m04 = importlib.import_module("src.04_build_master_matrices")

        m01.validate_bids_inputs(REPO_ROOT, bids_root, datasets=args.datasets)
        m02.run_preprocess_and_epoch(
            REPO_ROOT, bids_root, raw_work, datasets=args.datasets, overwrite=args.overwrite
        )
        m03.run_extract_eeg_features(
            REPO_ROOT, raw_work, datasets=args.datasets, max_workers=args.workers, overwrite=args.overwrite
        )
        m04.run_build_master_matrices(
            REPO_ROOT, bids_root, raw_work, derived_out_dir=REPO_ROOT / "derived_data",
            datasets=args.datasets, is_subset=False,
        )

    m05 = importlib.import_module("src.05_primary_rs_lmm")
    m06 = importlib.import_module("src.06_quality_and_condition_sensitivity")
    m07 = importlib.import_module("src.07_temporal_robustness")
    m08 = importlib.import_module("src.08_exploratory_analyses")
    m10 = importlib.import_module("src.10_generate_all_figures")

    m05.run_primary_analysis(REPO_ROOT, data_root)
    m06.run_quality_and_condition_sensitivity(REPO_ROOT, data_root)
    m07.run_temporal_robustness(REPO_ROOT, data_root)
    m08.run_exploratory_analyses(REPO_ROOT, data_root)
    m10.run_generate_all_figures(REPO_ROOT)

    if args.run_tests:
        print("\n" + "=" * 84)
        print(" RUNNING 3-TIER NUMERICAL REGRESSION SUITE")
        print("=" * 84)
        tmod = importlib.import_module("tests.test_expected_outputs")
        tmod.run_all_tests(REPO_ROOT)

    elapsed = time.time() - t0
    print(f"\n[DONE] Pipeline completed in {elapsed:.1f} s.")


if __name__ == "__main__":
    main()
