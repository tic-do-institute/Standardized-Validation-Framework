# Standardized Validation Framework

**Authoritative Reproducibility Repository** for:

> **Asymptotic Compression of Regulatory Responsiveness under Information-Metabolic Constraints**
> Takafumi Shiga (TIC-DO Institute, Tokyo, Japan; ORCID: `0009-0005-9912-9959`)

This repository provides the single, consolidated computational pipeline supporting the manuscript and its Supplementary Information (Main Tables 2-4, Supplementary Tables S2-S10, Main Figures 1-4, and Supplementary Figure S1).

Earlier developmental and pre-revision releases are preserved in the Git history (tagged `pre-rsos-v1.0`, `v2.0.0-rsos`, `v2.1.0-rsos`, `v2.1.1-rsos`, and `v2.1.2-rsos`). The current `main` branch (`v2.1.3-rsos`) is the authoritative implementation corresponding 1-to-1 to the manuscript.

---

## Repository Structure

```text
Standardized-Validation-Framework/
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitattributes
├── requirements.txt
├── requirements-lock.txt
├── reproduce_all.py
├── config/
│   ├── datasets.json / datasets.yaml
│   └── analysis.json / analysis.yaml
├── src/
│   ├── common_stats.py
│   ├── 01_load_and_validate_bids.py
│   ├── 02_preprocess_and_epoch.py
│   ├── 03_extract_eeg_features.py
│   ├── 04_build_master_matrices.py
│   ├── 05_primary_rs_lmm.py
│   ├── 06_quality_and_condition_sensitivity.py
│   ├── 07_temporal_robustness.py
│   ├── 08_exploratory_analyses.py
│   ├── 10_generate_all_figures.py
│   └── export_manuscript_tables.py
├── derived_data/        # 5 locked epoch-level feature CSVs (376 participants, 53,391 epochs; LF line endings)
├── manifests/           # OpenNeuro versions, DOIs, provenance audits, inclusion/channel/SHA-256 manifests
├── results/
│   ├── primary/         # Main Tables 2-4 CSVs
│   ├── supplementary/   # SI Tables S2-S10 & ds008104 subset sensitivity CSVs
│   ├── figures/         # Regenerated on demand by reproduce_all.py (rendered PNGs omitted from release archive)
│   └── manuscript_sync_dump_v21.json
└── tests/
    ├── test_expected_outputs.py   # 3-tier numerical regression & algorithm unit-test suite
    └── test_raw_and_features.py   # SampEn, 81-subj Table S10, ds003838 rescoring & raw-to-master smoke suite
```

---

## Quick Start: Two Reproducibility Modes

### Mode 1: Statistical & Figure Reproduction (`--mode from-derived`, default)

Reproduces all statistical tables (Main Tables 2-4, SI Tables S2-S9, `ds008104` 74-subject native subset sensitivity), all 600 dpi publication figures (Figures 1-4 and Figure S1), and executes the 3-tier numerical regression suite directly from the bundled epoch-level feature tables in `derived_data/` (no raw EEG download required):

```bash
# Recommended: exact verified pinned environment
pip install -r requirements-lock.txt
# Or minimal dependency specification (includes fooof==1.1.1 and scikit-learn for FastICA):
# pip install -r requirements.txt
python reproduce_all.py --mode from-derived --run-tests
```

To avoid duplicate deposition of rendered manuscript figures in a public repository, `results/figures/*.png` are excluded from the `v2.1.3-rsos` release archive and regenerated deterministically when running `reproduce_all.py` or `src/10_generate_all_figures.py`.

*Note:* Figure 4 (`src/10_generate_all_figures.py`) strictly reads the computed `results/primary/table3_primary_rs_lmm_15tests.csv` and `table2_dataset_specs_and_fit_quality.csv` and raises `FileNotFoundError` if absent (no hardcoded fallback values). All SHA-256 checksums in `manifests/data_versions.csv` are computed on LF (`\n`) line-ending CSV files (enforced cross-platform via `.gitattributes`).

### Mode 2: Full End-to-End Raw OpenNeuro Reproduction (`--mode from-raw`)

Re-runs BIDS validation (`01`), EEG preprocessing & epoching (`02`), Welch PSD / FOOOF v1.1 / LZC / SampEn extraction (`03`), master matrix & behavioral assembly (`04`), and all downstream statistical & figure modules (`05`-`10`) starting from raw OpenNeuro BIDS downloads (run in a separate working copy if comparing regenerated CSVs against the archived `derived_data/` checksums):

```bash
python reproduce_all.py --mode from-raw --bids-root /path/to/Openneuro --workers 4 --run-tests
```

To verify upstream raw-to-master equivalence (including `SampEn` cKDTree vs. reference NumPy bit-equivalence, full 81-subject SI Table S10 channel standardization, full 65-subject / 7,008-trial `ds003838` behavioral re-scoring, and representative subjects across all 5 datasets including the `ds008104` `sub-211` memory-safe polyphase 4096->250 Hz resampling path) in minutes:

```bash
python tests/test_raw_and_features.py --bids-root /path/to/Openneuro --data-root . --workers 4
```

---

## Datasets and Verified Processing Specifications

| Dataset | OpenNeuro Version | Paradigm | N | Epochs | Pure EEG ch | Verified Epoch Window |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `ds003655` | `v1.0.2` | Verbal WM (Primary) | 156 | 18,719 | 19 | `[0.5, 6.0] s` (5.5 s) |
| `ds003838` | `v1.0.6` | Auditory Digit Span | 65 | 7,008 | 63 | `[0.5, 2.5] s` (2.0 s) |
| `ds005095` | `v1.0.2` | Sternberg (3-15) | 48 | 9,590 | 63 | `[1.5, 3.5] s` (2.0 s) |
| `ds006040` | `v1.0.2` | EEG-fMRI gradCPT | 26 (73 runs) | 5,256 | 63 | `5.0 s` fixed (`S245`-`S155`) |
| `ds008104` | `v1.0.1` | Effort Anticipation | 81 | 12,818 | 64 | `[-2.0, 0.0] s` (2.0 s) |

* **Reference & ICA Verification:** All 350 standalone EEG participants retain their native acquisition reference (`custom_ref_applied = 0`, zero average-reference projectors) and contain channel `Fp1` (100% proxy availability). In `ds008104`, `sub-211` uses memory-safe `np.memmap` + `scipy.signal.resample_poly` (`up=125, down=2048`, 4096->250 Hz) as explicitly configured in `config/datasets.json` and `src/02_preprocess_and_epoch.py`.
* **Analytical Hierarchy:** The pipeline explicitly separates the **15 primary RS-LMM tests** (`05_primary_rs_lmm.py`) from **post hoc sensitivity analyses** (`06_quality_and_condition_sensitivity.py`, `07_temporal_robustness.py`) and **exploratory analyses** (`08_exploratory_analyses.py`). All primary and secondary RS-LMM models enforce multi-optimizer REML with L-BFGS polishing and central finite-difference profile gradient/Hessian diagnostics (`grad_linf < 0.05`, `hess_max_eig < -1e-4`, `re_min_eig >= 1e-6`).

---

## License

Code, scripts, manifests, and derived feature tables in this repository are released under the MIT License (`LICENSE`), matching the Data Accessibility statement in the manuscript. Underlying raw human EEG datasets remain governed by their respective OpenNeuro licenses (CC0 / PDDL).
