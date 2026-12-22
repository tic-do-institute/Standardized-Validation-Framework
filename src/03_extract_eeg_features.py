#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 03: Unified Epoched EEG Feature Extraction (Welch PSD, FOOOF v1.1, LZC, SampEn).
  - Applies identical Welch PSD (1-40 Hz, n_fft=250, n_overlap=125),
    FOOOFGroup (peak_width_limits=[1, 8], min_peak_height=0.1, max_n_peaks=6,
    aperiodic_mode='fixed', freq_range=[1.0, 40.0]),
    Lempel-Ziv Complexity (Kaspar & Schuster median binarization),
    and Sample Entropy (m=2, r=0.2*SD, exact cKDTree implementation bit-identical to pure NumPy).
  - Enforces pure cortical EEG channel selection (dropping EXG1-EXG8 / non-EEG channels)
    prior to PSD/FOOOF/complexity calculation (standardizing ds008104 to pure 64 ch).
"""
from __future__ import annotations

import argparse
import gc
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import mne
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.common_stats import DATASET_ORDER, load_configs, normalize_subject_id

warnings.filterwarnings("ignore")

NON_EEG_RE = re.compile(
    r"^(ECG|EKG|PPG|EOG|HEOG|VEOG|EXG\d*|Status|STI\d*|Trigger|Resp|GSR|EMG|Pupil|MISC)",
    re.I,
)


def lzc_pure(sig: np.ndarray) -> float:
    """Exact Kaspar & Schuster Lempel-Ziv complexity with median binarization."""
    median = np.median(sig)
    seq = (sig > median).astype(int).astype(str)
    s = "".join(seq)
    n = len(s)
    if n == 0:
        return 0.0
    c, l, i, k, k_max = 1, 1, 0, 1, 1
    while True:
        if l + k > n:
            break
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
        else:
            k_max = max(k_max, k)
            i += 1
            if i == l:
                c += 1
                l += k_max
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return float((c * np.log2(n)) / n)


def sampen_pure(sig: np.ndarray, m: int = 2, r_tol: float = 0.2) -> float:
    """Reference pure-NumPy Sample Entropy (used for algorithmic equivalence verification)."""
    x = np.asarray(sig, dtype=np.float64)
    r = r_tol * np.std(x)
    n = len(x)
    limit = n - m
    if limit <= 0 or r == 0.0 or not np.all(np.isfinite(x)):
        return float("nan")
    tm = np.lib.stride_tricks.sliding_window_view(x, window_shape=m)
    tm1 = np.lib.stride_tricks.sliding_window_view(x, window_shape=m + 1)
    A, B = 0, 0
    for i in range(limit):
        dist_m = np.max(np.abs(tm[:limit] - tm[i]), axis=1)
        A += int(np.sum(dist_m <= r)) - 1
        dist_m1 = np.max(np.abs(tm1[:limit] - tm1[i]), axis=1)
        B += int(np.sum(dist_m1 <= r)) - 1
    if A <= 0 or B <= 0:
        return float("nan")
    return float(-np.log(B / A))


def sampen_kdtree_exact(sig: np.ndarray, m: int = 2, r_tol: float = 0.2) -> float:
    """Exact Chebyshev-metric Sample Entropy via cKDTree (mathematically identical to sampen_pure)."""
    x = np.asarray(sig, dtype=np.float64)
    r = r_tol * np.std(x)
    n = len(x)
    limit = n - m
    if limit <= 0 or r == 0.0 or not np.all(np.isfinite(x)):
        return float("nan")
    tm = np.lib.stride_tricks.sliding_window_view(x, window_shape=m)[:limit]
    tm1 = np.lib.stride_tricks.sliding_window_view(x, window_shape=m + 1)[:limit]
    tree_m = cKDTree(tm)
    A = int(tree_m.count_neighbors(tree_m, r, p=np.inf)) - limit
    if A <= 0:
        return float("nan")
    tree_m1 = cKDTree(tm1)
    B = int(tree_m1.count_neighbors(tree_m1, r, p=np.inf)) - limit
    if B <= 0:
        return float("nan")
    return float(-np.log(B / A))


def _compute_epoch_complexity_worker(ep_sig: np.ndarray) -> tuple[float, float]:
    n_ch = ep_sig.shape[0]
    l_vals = [lzc_pure(ep_sig[c, :]) for c in range(n_ch)]
    s_vals = [sampen_kdtree_exact(ep_sig[c, :]) for c in range(n_ch)]
    return float(np.nanmean(l_vals)), float(np.nanmean(s_vals))


def extract_features_for_dataset(
    ds_name: str,
    raw_work_dir: Path,
    spec: Dict,
    max_workers: int = 4,
    overwrite: bool = False,
) -> Path:
    from fooof import FOOOFGroup

    epo_dir = raw_work_dir / ds_name / "epochs"
    out_csv = raw_work_dir / ds_name / f"{ds_name}_extracted_features.csv"
    if out_csv.exists() and not overwrite:
        print(f"[03][{ds_name}] Using existing extracted features -> {out_csv}")
        return out_csv

    epo_files = sorted(epo_dir.glob("*_epo.fif"))
    if not epo_files:
        raise FileNotFoundError(f"No epoch FIF files found in {epo_dir}. Run Module 02 first.")

    fg = FOOOFGroup(
        peak_width_limits=[1, 8],
        min_peak_height=0.1,
        max_n_peaks=6,
        aperiodic_mode="fixed",
        verbose=False,
    )
    freq_range = [1.0, 40.0]
    expected_ch = int(spec["n_channels"])
    rows: List[Dict[str, object]] = []

    print(f"[03][{ds_name}] Extracting PSD/FOOOF/LZC/SampEn across {len(epo_files)} epoch file(s)...")
    pool_ctx = ProcessPoolExecutor(max_workers=max_workers) if max_workers > 1 else None
    try:
        for idx_f, fp in enumerate(epo_files, 1):
            s_id = normalize_subject_id(fp.name.split("_")[0])
            epochs = mne.read_epochs(fp, preload=True, verbose="ERROR")
            keep_chs = [ch for ch in epochs.ch_names if not NON_EEG_RE.search(ch)]
            if len(keep_chs) != len(epochs.ch_names):
                epochs.pick(keep_chs)
            if len(epochs.ch_names) != expected_ch:
                raise ValueError(
                    f"[{ds_name}] {fp.name}: expected {expected_ch} cortical channels after non-EEG drop, "
                    f"got {len(epochs.ch_names)}"
                )

            psd_obj = epochs.compute_psd(
                method="welch", fmin=1.0, fmax=40.0, n_fft=250, n_overlap=125, verbose="ERROR"
            )
            psd_arr = psd_obj.get_data()
            freqs_arr = psd_obj.freqs
            ep_data = epochs.get_data()
            meta = epochs.metadata.reset_index(drop=True)
            n_ep = ep_data.shape[0]

            if pool_ctx is not None:
                comp_res = list(pool_ctx.map(_compute_epoch_complexity_worker, [ep_data[i] for i in range(n_ep)]))
            else:
                comp_res = [_compute_epoch_complexity_worker(ep_data[i]) for i in range(n_ep)]

            for i_ep in range(n_ep):
                ep_psd = psd_arr[i_ep]
                if not np.all(np.isfinite(ep_psd) & (ep_psd > 0.0)):
                    continue
                fg.fit(freqs_arr, ep_psd, freq_range)
                exps = fg.get_params("aperiodic_params")[:, 1]
                r2s = fg.get_params("r_squared")
                errs = fg.get_params("error")
                lzc_v, sam_v = comp_res[i_ep]

                rec: Dict[str, object] = {
                    "subject": s_id,
                    "spectral_exponent": float(np.nanmean(exps)),
                    "ep_mean_r2": float(np.nanmean(r2s)),
                    "ep_mean_err": float(np.nanmean(errs)),
                    "lzc": float(lzc_v),
                    "sampen": float(sam_v),
                }
                mrow = meta.iloc[i_ep]
                if ds_name == "ds006040":
                    rec.update({
                        "run_norm": str(mrow["run_norm"]),
                        "is_recovered_run": bool(mrow["is_recovered_run"]),
                        "epoch_index": int(mrow["epoch_index"]),
                        "n_epochs_in_run": int(mrow["n_epochs_in_run"]),
                        "is_edge_epoch": bool(mrow["is_edge_epoch"]),
                        "elapsed_time_sec": float(mrow["elapsed_time_sec"]),
                    })
                else:
                    rec["trial_index"] = int(mrow["trial_index"])
                    if ds_name == "ds003655":
                        rec["memory_load"] = int(mrow["memory_load"])
                        rec["manipulation"] = int(mrow["manipulation"])
                    elif ds_name == "ds005095":
                        rec["memory_load"] = int(mrow["memory_load"])
                    elif ds_name == "ds008104":
                        rec["effort_load"] = int(mrow["effort_load"])
                        rec["frustration"] = int(mrow["frustration"])
                rows.append(rec)

            if idx_f % 20 == 0 or idx_f == len(epo_files):
                print(f"  [{ds_name}] {idx_f}/{len(epo_files)} files done (rows={len(rows)})")
            del epochs, psd_obj, psd_arr, ep_data
            gc.collect()
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    df_out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"[03][{ds_name}] Saved extracted features ({len(df_out)} rows) -> {out_csv}")
    return out_csv


def run_extract_eeg_features(
    repo_root: Path,
    raw_work_dir: Path,
    datasets: Optional[List[str]] = None,
    max_workers: int = 4,
    overwrite: bool = False,
) -> None:
    ds_cfg, _ = load_configs(repo_root)
    target_ds = datasets if datasets else DATASET_ORDER
    for ds_name in target_ds:
        spec = ds_cfg["datasets"][ds_name]
        extract_features_for_dataset(ds_name, raw_work_dir, spec, max_workers=max_workers, overwrite=overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--raw-work-dir", type=Path, default=Path("raw_work"))
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_extract_eeg_features(
        args.repo_root.resolve(), args.raw_work_dir.resolve(),
        datasets=args.datasets, max_workers=args.workers, overwrite=args.overwrite,
    )
