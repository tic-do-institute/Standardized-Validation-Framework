#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 01: OpenNeuro BIDS Input Discovery and Integrity Validation.
  - Verifies local presence of the 5 OpenNeuro BIDS dataset directories.
  - Validates Fp1 channel availability across standalone EEG subjects in BIDS channels.tsv.
  - Validates ds008104 direct-binary (.fdt + channels.tsv + events.tsv) file availability
    for all 80 included participants.
  - Validates ds006040 desc-anc0qrsrm EEGLAB .set file count (84 candidate runs).
  - Writes manifests/bids_validation_report.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.common_stats import DATASET_ORDER, load_configs


def _no_deriv(p: Path) -> bool:
    return not any(part.lower().startswith("derivatives") for part in p.parts)


def validate_bids_inputs(
    repo_root: Path,
    bids_root: Path,
    datasets: Optional[List[str]] = None,
) -> pd.DataFrame:
    ds_cfg, _ = load_configs(repo_root)
    target_ds = datasets if datasets else DATASET_ORDER

    out_dir = repo_root / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    for ds_name in target_ds:
        spec = ds_cfg["datasets"][ds_name]
        ds_dir = bids_root / ds_name
        if not ds_dir.exists():
            raise FileNotFoundError(
                f"Required OpenNeuro BIDS directory not found for {ds_name}: {ds_dir}"
            )

        n_raw_files = 0
        fp1_ok = 0
        fp1_total = 0
        notes = []

        if ds_name == "ds003655":
            tsvs = [p for p in sorted(ds_dir.rglob("*_channels.tsv")) if _no_deriv(p)]
            fp1_total = len(tsvs)
            n_raw_files = fp1_total
            for t in tsvs:
                df_c = pd.read_csv(t, sep="\t")
                if "Fp1" in set(df_c["name"].astype(str).str.strip()):
                    fp1_ok += 1
            notes.append(f"VerbalWorkingMemory BIDS channels.tsv={fp1_total}")

        elif ds_name == "ds003838":
            tsvs = [p for p in sorted(ds_dir.rglob("*task-memory_channels.tsv")) if _no_deriv(p)]
            behs = [p for p in sorted(ds_dir.rglob("*task-memory_beh.tsv")) if _no_deriv(p)]
            fp1_total = len(tsvs)
            n_raw_files = len(tsvs)
            for t in tsvs:
                df_c = pd.read_csv(t, sep="\t")
                if "Fp1" in set(df_c["name"].astype(str).str.strip()):
                    fp1_ok += 1
            notes.append(f"task-memory channels.tsv={len(tsvs)}, beh.tsv={len(behs)}")

        elif ds_name == "ds005095":
            tsvs = [p for p in sorted(ds_dir.rglob("*_channels.tsv")) if _no_deriv(p)]
            fp1_total = len(tsvs)
            n_raw_files = fp1_total
            for t in tsvs:
                df_c = pd.read_csv(t, sep="\t")
                if "Fp1" in set(df_c["name"].astype(str).str.strip()):
                    fp1_ok += 1
            notes.append(f"Sternberg channels.tsv={fp1_total}")

        elif ds_name == "ds006040":
            sets = sorted(ds_dir.rglob("*task-GRADON*run-*desc-anc0qrsrm_eeg.set"))
            n_raw_files = len(sets)
            notes.append(f"desc-anc0qrsrm_eeg.set files={n_raw_files} (expected 84 before NaN-in-task exclusion)")

        elif ds_name == "ds008104":
            subjs = spec["target_subjects"]
            missing_fdt = []
            for s_id in subjs:
                eeg_dir = ds_dir / f"sub-{s_id}" / "eeg"
                fdt = eeg_dir / f"sub-{s_id}_task-FNReffortstudy_eeg.fdt"
                ch_tsv = eeg_dir / f"sub-{s_id}_task-FNReffortstudy_channels.tsv"
                ev_tsv = eeg_dir / f"sub-{s_id}_task-FNReffortstudy_events.tsv"
                if fdt.exists() and ch_tsv.exists() and ev_tsv.exists():
                    n_raw_files += 1
                    fp1_total += 1
                    df_c = pd.read_csv(ch_tsv, sep="\t")
                    if "Fp1" in set(df_c["name"].astype(str).str.strip()):
                        fp1_ok += 1
                else:
                    missing_fdt.append(s_id)
            if missing_fdt:
                raise FileNotFoundError(
                    f"ds008104 missing .fdt/channels/events files for subjects: {missing_fdt[:10]}"
                )
            notes.append(f"Direct .fdt binary inputs verified for {n_raw_files}/80 subjects")

        rows.append({
            "dataset": ds_name,
            "openneuro_version": spec["openneuro_version"],
            "doi": spec["doi"],
            "bids_dir": str(ds_dir),
            "n_raw_files_found": n_raw_files,
            "fp1_checked_files": fp1_total,
            "fp1_present_files": fp1_ok,
            "epoch_window": spec["epoch_window"],
            "notes": "; ".join(notes),
        })
        print(f"[01] Validated {ds_name} ({spec['openneuro_version']}): {notes[0]}")

    df_rep = pd.DataFrame(rows)
    out_csv = out_dir / "bids_validation_report.csv"
    df_rep.to_csv(out_csv, index=False)
    print(f"[01] Saved BIDS validation manifest -> {out_csv}")
    return df_rep


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()
    validate_bids_inputs(args.repo_root.resolve(), args.bids_root.resolve(), args.datasets)
