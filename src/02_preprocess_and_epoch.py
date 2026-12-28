#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 02: Authoritative Raw-to-Epoch Preprocessing Pipeline (All 5 OpenNeuro Datasets).
  - Preserves native acquisition reference (NO common average re-referencing is applied).
  - Standalone EEG cohorts (ds003655, ds003838, ds005095, ds008104):
      pick('eeg') -> resample(250 Hz) -> bandpass 1.0-45.0 Hz FIR (firwin) ->
      notch 50.0 Hz FIR (firwin) -> ICA (random_state=42, max_iter='auto',
      n_components=min(15 or 20, n_ch-1), EOG proxy='Fp1') ->
      dataset-specific trial epoching with baseline=None.
  - Simultaneous EEG-fMRI cohort (ds006040):
      desc-anc0qrsrm EEGLAB .set -> drop ECG/EKG (63 cortical ch) ->
      crop-first [S245, S155] -> verify 0 NaNs/Infs inside task window (73/84 runs) ->
      resample(250 Hz) -> bandpass 1.0-45.0 Hz FIR -> notch 60.0 Hz FIR ->
      5.0 s non-overlapping fixed-length epochs.
  - Also records SI Table S10 (ds008104 channel-count & order standardization audit)
    and manifests/ds006040_84run_inclusion_inventory.csv.
"""
from __future__ import annotations

import argparse
import gc
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import mne
import numpy as np
import pandas as pd
from mne_bids import BIDSPath, get_entity_vals, read_raw_bids
from scipy.signal import resample_poly

from src.common_stats import DATASET_ORDER, load_configs, normalize_subject_id

warnings.filterwarnings("ignore")

NON_EEG_RE = re.compile(
    r"^(ECG|EKG|PPG|EOG|HEOG|VEOG|EXG\d*|Status|STI\d*|Trigger|Resp|GSR|EMG|Pupil|MISC)",
    re.I,
)


def _norm_run(x: str) -> str:
    s = re.sub(r"^run-", "", str(x).strip(), flags=re.I)
    try:
        return str(int(float(s)))
    except Exception:
        return s


def _preprocess_standalone_raw(
    raw: mne.io.BaseRaw,
    resample_hz: float,
    l_freq: float,
    h_freq: float,
    notch_hz: float,
    ica_max_comp: int,
    ica_seed: int,
    skip_resample: bool = False,
) -> mne.io.BaseRaw:
    """
    Exact standalone EEG preprocessing sequence preserving native reference:
      pick('eeg') -> resample(250 Hz; skipped if already polyphase-resampled) ->
      bandpass(1-45 Hz) -> notch(50 Hz) -> Fp1-proxy ICA.
    """
    raw.pick("eeg")
    if not skip_resample:
        raw.resample(resample_hz, verbose=False)
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", verbose=False)
    raw.notch_filter(freqs=notch_hz, fir_design="firwin", verbose=False)

    n_comps = min(int(ica_max_comp), len(raw.ch_names) - 1)
    ica = mne.preprocessing.ICA(n_components=n_comps, random_state=int(ica_seed), max_iter="auto")
    ica.fit(raw, verbose=False)

    if "Fp1" not in raw.ch_names:
        raise ValueError(f"Expected EOG proxy channel 'Fp1' missing from {raw.ch_names[:5]}")
    eog_indices, _ = ica.find_bads_eog(raw, ch_name="Fp1", verbose=False)
    ica.exclude = eog_indices

    raw_clean = raw.copy()
    ica.apply(raw_clean, verbose=False)
    assert int(raw_clean.info.get("custom_ref_applied", 0)) == 0, "Unexpected custom reference applied."
    return raw_clean


def preprocess_and_epoch_ds003655(
    bids_dir: Path,
    out_root: Path,
    spec: Dict,
    subject_filter: Optional[Sequence[str]] = None,
    overwrite: bool = False,
) -> None:
    pre = spec["preprocessing"]
    epo_dir = out_root / "ds003655" / "epochs"
    epo_dir.mkdir(parents=True, exist_ok=True)

    all_subjs = sorted(get_entity_vals(bids_dir, "subject"))
    valid_subjs = [
        s for s in all_subjs
        if BIDSPath(subject=s, task="VerbalWorkingMemory", datatype="eeg", suffix="eeg", root=bids_dir).fpath.exists()
    ]
    if subject_filter is not None:
        wanted = {normalize_subject_id(x) for x in subject_filter}
        valid_subjs = [s for s in valid_subjs if normalize_subject_id(s) in wanted]

    target_markers = {
        "delay period: 5R": (5, 0),
        "delay period: 5M": (5, 1),
        "delay period: 6R": (6, 0),
        "delay period: 6M": (6, 1),
        "delay period: 7R": (7, 0),
        "delay period: 7M": (7, 1),
    }

    print(f"[02][ds003655] Processing {len(valid_subjs)} subject(s)...")
    for subj in valid_subjs:
        out_epo = epo_dir / f"sub-{subj}_task-vwm_desc-epoched_epo.fif"
        if out_epo.exists() and not overwrite:
            continue
        bp = BIDSPath(subject=subj, task="VerbalWorkingMemory", datatype="eeg", suffix="eeg", root=bids_dir)
        raw = read_raw_bids(bids_path=bp, verbose=False)
        raw.load_data(verbose=False)
        raw_clean = _preprocess_standalone_raw(
            raw, pre["resample_hz"], pre["bandpass_hz"][0], pre["bandpass_hz"][1],
            pre["notch_hz"], pre["ica_max_components"], pre["ica_random_state"],
        )
        events, event_id = mne.events_from_annotations(raw_clean, verbose=False)
        id_to_marker = {v: k for k, v in event_id.items()}

        t_events, meta_rows = [], []
        g_idx = 0
        for ev in events:
            m_str = id_to_marker.get(ev[2], "").strip()
            if m_str in target_markers:
                g_idx += 1
                load_lv, manip_lv = target_markers[m_str]
                t_events.append(ev)
                meta_rows.append({
                    "trial_index": g_idx,
                    "memory_load": load_lv,
                    "manipulation": manip_lv,
                    "marker_id": m_str,
                })
        if t_events:
            epochs = mne.Epochs(
                raw_clean, np.asarray(t_events),
                tmin=float(spec["epoch_tmin"]), tmax=float(spec["epoch_tmax"]),
                baseline=None, preload=True, verbose=False,
            )
            epochs.metadata = pd.DataFrame(meta_rows)
            epochs.save(out_epo, overwrite=True, verbose=False)
            print(f"  [ds003655] sub-{subj}: saved {len(epochs)} epochs ({len(epochs.ch_names)} ch)")
        del raw, raw_clean
        gc.collect()


def preprocess_and_epoch_ds003838(
    bids_dir: Path,
    out_root: Path,
    spec: Dict,
    subject_filter: Optional[Sequence[str]] = None,
    overwrite: bool = False,
) -> None:
    pre = spec["preprocessing"]
    epo_dir = out_root / "ds003838" / "epochs"
    epo_dir.mkdir(parents=True, exist_ok=True)

    all_subjs = sorted(get_entity_vals(bids_dir, "subject"))
    valid_subjs = [
        s for s in all_subjs
        if BIDSPath(subject=s, task="memory", datatype="eeg", suffix="eeg", root=bids_dir).fpath.exists()
    ]
    if subject_filter is not None:
        wanted = {normalize_subject_id(x) for x in subject_filter}
        valid_subjs = [s for s in valid_subjs if normalize_subject_id(s) in wanted]

    print(f"[02][ds003838] Processing {len(valid_subjs)} subject(s)...")
    for subj in valid_subjs:
        out_epo = epo_dir / f"sub-{subj}_task-memory_desc-epoched_epo.fif"
        if out_epo.exists() and not overwrite:
            continue
        bp = BIDSPath(subject=subj, task="memory", datatype="eeg", suffix="eeg", root=bids_dir)
        try:
            raw = read_raw_bids(bids_path=bp, verbose=False)
            raw.load_data(verbose=False)
            raw_clean = _preprocess_standalone_raw(
                raw, pre["resample_hz"], pre["bandpass_hz"][0], pre["bandpass_hz"][1],
                pre["notch_hz"], pre["ica_max_components"], pre["ica_random_state"],
            )
            events, event_id = mne.events_from_annotations(raw_clean, verbose=False)
            id_to_marker = {v: k for k, v in event_id.items()}

            g_idx = 0
            mem_events, meta_rows = [], []
            for ev in events:
                m_name = id_to_marker.get(ev[2], "")
                if "(last)" in m_name:
                    g_idx += 1
                    if "memory" in m_name:
                        mem_events.append(ev)
                        meta_rows.append({
                            "trial_index": g_idx,
                            "eeg_correct": 1 if "correct" in m_name else 0,
                            "marker": m_name,
                        })
            if mem_events:
                epochs = mne.Epochs(
                    raw_clean, np.asarray(mem_events),
                    tmin=float(spec["epoch_tmin"]), tmax=float(spec["epoch_tmax"]),
                    baseline=None, preload=True, verbose=False,
                )
                epochs.metadata = pd.DataFrame(meta_rows)
                epochs.save(out_epo, overwrite=True, verbose=False)
                print(f"  [ds003838] sub-{subj}: saved {len(epochs)} epochs ({len(epochs.ch_names)} ch)")
        except Exception as exc:
            print(f"  [ds003838][WARN] Skipped sub-{subj}: {exc}")
        finally:
            gc.collect()


def preprocess_and_epoch_ds005095(
    bids_dir: Path,
    out_root: Path,
    spec: Dict,
    subject_filter: Optional[Sequence[str]] = None,
    overwrite: bool = False,
) -> None:
    pre = spec["preprocessing"]
    epo_dir = out_root / "ds005095" / "epochs"
    epo_dir.mkdir(parents=True, exist_ok=True)

    valid_exts = {".vhdr", ".edf", ".bdf", ".set"}
    load_mapping = {
        "31": 3, "32": 3,
        "61": 6, "62": 6,
        "91": 9, "92": 9,
        "121": 12, "122": 12,
        "151": 15, "152": 15,
    }
    subjs = sorted(get_entity_vals(bids_dir, "subject"))
    if subject_filter is not None:
        wanted = {normalize_subject_id(x) for x in subject_filter}
        subjs = [s for s in subjs if normalize_subject_id(s) in wanted]

    print(f"[02][ds005095] Processing {len(subjs)} subject(s)...")
    for subj in subjs:
        q = BIDSPath(subject=subj, datatype="eeg", suffix="eeg", root=bids_dir)
        matched = q.match()
        target_bp = next((p for p in matched if p.extension in valid_exts), None)
        if target_bp is None:
            continue
        actual_task = target_bp.task or "STERNBERG"
        out_epo = epo_dir / f"sub-{subj}_task-{actual_task}_desc-epoched_epo.fif"
        if out_epo.exists() and not overwrite:
            continue

        raw = read_raw_bids(bids_path=target_bp, verbose=False)
        raw.load_data(verbose=False)
        raw_clean = _preprocess_standalone_raw(
            raw, pre["resample_hz"], pre["bandpass_hz"][0], pre["bandpass_hz"][1],
            pre["notch_hz"], pre["ica_max_components"], pre["ica_random_state"],
        )
        events, event_id = mne.events_from_annotations(raw_clean, verbose=False)
        id_to_marker = {v: k for k, v in event_id.items()}

        t_events, meta_rows = [], []
        seen_samples = set()
        t_idx = 0
        for ev in events:
            sample_time = int(ev[0])
            m_raw = id_to_marker.get(ev[2], "")
            m_clean = m_raw.replace("Stimulus/", "").replace("S", "").replace(" ", "").strip()
            if m_clean in load_mapping:
                if sample_time in seen_samples:
                    continue
                seen_samples.add(sample_time)
                t_idx += 1
                t_events.append(ev)
                meta_rows.append({
                    "trial_index": t_idx,
                    "memory_load": load_mapping[m_clean],
                    "marker_original": m_raw,
                })
        if t_events:
            epochs = mne.Epochs(
                raw_clean, np.asarray(t_events),
                tmin=float(spec["epoch_tmin"]), tmax=float(spec["epoch_tmax"]),
                baseline=None, preload=True, event_repeated="drop", verbose=False,
            )
            if len(epochs) != len(meta_rows):
                df_m = pd.DataFrame(meta_rows)
                valid_idx = [i for i, ev in enumerate(t_events) if ev[0] in epochs.events[:, 0]]
                df_m = df_m.iloc[valid_idx].reset_index(drop=True)
            else:
                df_m = pd.DataFrame(meta_rows)
            epochs.metadata = df_m
            epochs.save(out_epo, overwrite=True, verbose=False)
            print(f"  [ds005095] sub-{subj}: saved {len(epochs)} epochs ({len(epochs.ch_names)} ch)")
        del raw, raw_clean
        gc.collect()


def preprocess_and_epoch_ds006040(
    bids_dir: Path,
    out_root: Path,
    repo_root: Path,
    spec: Dict,
    subject_filter: Optional[Sequence[str]] = None,
    overwrite: bool = False,
) -> None:
    pre = spec["preprocessing"]
    epo_dir = out_root / "ds006040" / "epochs"
    epo_dir.mkdir(parents=True, exist_ok=True)

    qrs_sets = sorted(bids_dir.rglob("*task-GRADON*run-*desc-anc0qrsrm_eeg.set"))
    if subject_filter is not None:
        wanted = {normalize_subject_id(x) for x in subject_filter}
        qrs_sets = [sf for sf in qrs_sets if normalize_subject_id(sf.name.split("_")[0]) in wanted]

    inv_rows = []
    print(f"[02][ds006040] Processing {len(qrs_sets)} desc-anc0qrsrm run(s) (crop-first S245-S155)...")
    for sf in qrs_sets:
        s_id = normalize_subject_id(sf.name.split("_")[0])
        r_norm = _norm_run(next((x for x in sf.name.split("_") if "run-" in x), "run-0"))
        out_epo = epo_dir / f"sub-{s_id}_run-{r_norm}_desc-cropfirst_epo.fif"

        raw = mne.io.read_raw_eeglab(sf, preload=True, verbose="ERROR")
        keep_chs = [ch for ch in raw.ch_names if ch.strip().upper() not in ("ECG", "EKG")]
        raw.pick(keep_chs)

        ann = raw.annotations
        s245 = [float(o) for o, d in zip(ann.onset, ann.description) if "245" in str(d)]
        s155 = [float(o) for o, d in zip(ann.onset, ann.description) if "155" in str(d)]
        if not (s245 and s155):
            inv_rows.append({"subject": s_id, "run_norm": r_norm, "status": "EXCLUDED_MISSING_TRIGGERS"})
            del raw
            gc.collect()
            continue

        t0 = s245[0]
        t1 = min(s155[-1], float(raw.times[-1]))
        full_nans = int(np.isnan(raw.get_data()).sum())
        raw_crop = raw.copy().crop(tmin=t0, tmax=t1)
        cdata = raw_crop.get_data()
        crop_nans = int(np.isnan(cdata).sum())
        crop_infs = int(np.isinf(cdata).sum())
        del raw, cdata

        if crop_nans > 0 or crop_infs > 0:
            inv_rows.append({
                "subject": s_id, "run_norm": r_norm,
                "s245_sec": round(t0, 2), "s155_sec": round(t1, 2),
                "full_raw_nans": full_nans, "task_crop_nans": crop_nans,
                "n_5s_epochs": 0, "status": "EXCLUDED_NAN_INSIDE_TASK",
            })
            del raw_crop
            gc.collect()
            continue

        if out_epo.exists() and not overwrite:
            eps = mne.read_epochs(out_epo, preload=False, verbose="ERROR")
            n_ep = len(eps)
            del eps
        else:
            raw_crop.resample(pre["resample_hz"], verbose="ERROR")
            raw_crop.filter(l_freq=pre["bandpass_hz"][0], h_freq=pre["bandpass_hz"][1], fir_design="firwin", verbose="ERROR")
            raw_crop.notch_filter(freqs=pre["notch_hz"], fir_design="firwin", verbose="ERROR")
            eps = mne.make_fixed_length_epochs(raw_crop, duration=float(spec["epoch_duration_sec"]), preload=True, verbose="ERROR")
            n_ep = len(eps)
            eps.metadata = pd.DataFrame({
                "subject": [s_id] * n_ep,
                "run_norm": [r_norm] * n_ep,
                "is_recovered_run": [bool(full_nans > 0)] * n_ep,
                "epoch_index": np.arange(1, n_ep + 1, dtype=int),
                "n_epochs_in_run": [n_ep] * n_ep,
                "is_edge_epoch": [(i == 0 or i == n_ep - 1) for i in range(n_ep)],
                "elapsed_time_sec": [float(i * float(spec["epoch_duration_sec"])) for i in range(n_ep)],
            })
            eps.save(out_epo, overwrite=True, verbose="ERROR")
            del eps

        inv_rows.append({
            "subject": s_id, "run_norm": r_norm,
            "s245_sec": round(t0, 2), "s155_sec": round(t1, 2),
            "full_raw_nans": full_nans, "task_crop_nans": 0,
            "n_5s_epochs": n_ep,
            "status": "INCLUDED_RECOVERED_6RUN" if full_nans > 0 else "INCLUDED_CLEAN_67RUN",
        })
        del raw_crop
        gc.collect()

    inv_dir = repo_root / "manifests"
    inv_dir.mkdir(parents=True, exist_ok=True)
    inv_csv = inv_dir / ("ds006040_run_inclusion_subset.csv" if subject_filter else "ds006040_84run_inclusion_inventory.csv")
    pd.DataFrame(inv_rows).to_csv(inv_csv, index=False)
    print(f"  [ds006040] Saved run inclusion inventory -> {inv_csv}")


def preprocess_and_epoch_ds008104(
    bids_dir: Path,
    out_root: Path,
    repo_root: Path,
    spec: Dict,
    subject_filter: Optional[Sequence[str]] = None,
    overwrite: bool = False,
) -> None:
    pre = spec["preprocessing"]
    epo_dir = out_root / "ds008104" / "epochs"
    epo_dir.mkdir(parents=True, exist_ok=True)

    subjs = list(spec["target_subjects"])
    if subject_filter is not None:
        wanted = {normalize_subject_id(x) for x in subject_filter}
        subjs = [s for s in subjs if normalize_subject_id(s) in wanted]

    target_markers = {
        "10": (0, 0),
        "11": (1, 0),
        "40": (0, 1),
        "41": (1, 1),
    }

    s10_rows = []
    ref_64_chs: Optional[List[str]] = None

    print(f"[02][ds008104] Processing {len(subjs)} subject(s) via direct .fdt binary reconstruction...")
    for s_id in subjs:
        out_epo = epo_dir / f"sub-{s_id}_task-effort_desc-epoched_epo.fif"
        eeg_dir = bids_dir / f"sub-{s_id}" / "eeg"
        fdt_path = eeg_dir / f"sub-{s_id}_task-FNReffortstudy_eeg.fdt"
        ch_path = eeg_dir / f"sub-{s_id}_task-FNReffortstudy_channels.tsv"
        ev_path = eeg_dir / f"sub-{s_id}_task-FNReffortstudy_events.tsv"

        df_ch = pd.read_csv(ch_path, sep="\t")
        ch_names = df_ch["name"].astype(str).str.strip().tolist()
        pure_64 = [c for c in ch_names if not NON_EEG_RE.search(c)]
        exg_chs = [c for c in ch_names if NON_EEG_RE.search(c)]
        if len(ch_names) == 64 and ref_64_chs is None:
            ref_64_chs = list(ch_names)

        row_s10 = {
            "subject": f"sub-{s_id}",
            "raw_n_channels": len(ch_names),
            "pure_eeg_n_channels": len(pure_64),
            "dropped_non_eeg": ",".join(exg_chs),
            "exact_64ch_order_match": bool(ref_64_chs is not None and pure_64 == ref_64_chs),
            "master_epochs": 0,
        }
        s10_rows.append(row_s10)

        if out_epo.exists() and not overwrite:
            eps_exist = mne.read_epochs(out_epo, preload=False, verbose="ERROR")
            row_s10["master_epochs"] = int(len(eps_exist))
            del eps_exist
            continue

        # Direct 32-bit float Fortran-order binary read (bypasses corrupted OpenNeuro .set headers)
        n_ch = len(ch_names)
        scale_v = float(pre["fdt_uv_to_v_scale"])
        polyphase_subjs = {normalize_subject_id(x) for x in pre.get("polyphase_memmap_subjects", ["211"])}
        use_polyphase = normalize_subject_id(s_id) in polyphase_subjs

        if use_polyphase:
            # Memory-safe channel-wise polyphase resampling (4096 Hz * 125 / 2048 = 250.0 Hz)
            up = int(pre.get("polyphase_up", 125))
            down = int(pre.get("polyphase_down", 2048))
            n_samp = fdt_path.stat().st_size // (4 * n_ch)
            mm = np.memmap(fdt_path, dtype=np.float32, mode="r", shape=(n_ch, n_samp), order="F")
            n_target = int(np.ceil(n_samp * up / down))
            data = np.empty((n_ch, n_target), dtype=np.float64)
            for c_idx in range(n_ch):
                sig = np.asarray(mm[c_idx, :], dtype=np.float64) * scale_v
                rs = resample_poly(sig, up=up, down=down)
                data[c_idx, :len(rs)] = rs[:n_target]
                if len(rs) < n_target:
                    data[c_idx, len(rs):] = rs[-1]
            del mm
            gc.collect()
            info = mne.create_info(ch_names=ch_names, sfreq=float(pre["resample_hz"]), ch_types=["eeg"] * n_ch)
            raw = mne.io.RawArray(data, info, verbose=False)
        else:
            data = np.fromfile(fdt_path, dtype=np.float32)
            n_samp = len(data) // n_ch
            data = data.reshape((n_ch, n_samp), order="F").astype(np.float64) * scale_v
            info = mne.create_info(ch_names=ch_names, sfreq=float(pre["fdt_sfreq_hz"]), ch_types=["eeg"] * n_ch)
            raw = mne.io.RawArray(data, info, verbose=False)

        df_ev = pd.read_csv(ev_path, sep="\t")
        onsets = df_ev["onset"].to_numpy(dtype=float)
        descs = df_ev["value"].fillna(-1).astype(int).astype(str).to_numpy()
        raw.set_annotations(mne.Annotations(onset=onsets, duration=np.zeros_like(onsets), description=descs))

        # Exact preprocessing & epoching matching original Module 02/03; EXG1-EXG8 dropped in Module 03
        raw_clean = _preprocess_standalone_raw(
            raw, pre["resample_hz"], pre["bandpass_hz"][0], pre["bandpass_hz"][1],
            pre["notch_hz"], pre["ica_max_components"], pre["ica_random_state"],
            skip_resample=use_polyphase,
        )
        events, event_id = mne.events_from_annotations(raw_clean, verbose=False)
        id_to_marker = {v: k for k, v in event_id.items()}

        g_idx = 0
        t_events, meta_rows = [], []
        for ev in events:
            m_str = id_to_marker.get(ev[2], "").strip()
            if m_str in target_markers:
                g_idx += 1
                eff_lv, fru_lv = target_markers[m_str]
                t_events.append(ev)
                meta_rows.append({
                    "trial_index": g_idx,
                    "effort_load": eff_lv,
                    "frustration": fru_lv,
                    "marker_id": int(m_str),
                })
        if t_events:
            epochs = mne.Epochs(
                raw_clean, np.asarray(t_events),
                tmin=float(spec["epoch_tmin"]), tmax=float(spec["epoch_tmax"]),
                baseline=None, preload=True, verbose=False,
            )
            epochs.metadata = pd.DataFrame(meta_rows)
            epochs.save(out_epo, overwrite=True, verbose=False)
            row_s10["master_epochs"] = int(len(epochs))
            print(f"  [ds008104] sub-{s_id}: saved {len(epochs)} epochs (raw_ch={n_ch}, pure_eeg={len(pure_64)})")
        del data, raw, raw_clean
        gc.collect()

    if ref_64_chs is not None:
        for row in s10_rows:
            s_id = row["subject"].replace("sub-", "")
            ch_path = bids_dir / f"sub-{s_id}" / "eeg" / f"sub-{s_id}_task-FNReffortstudy_channels.tsv"
            chs = pd.read_csv(ch_path, sep="\t")["name"].astype(str).str.strip().tolist()
            pure_64 = [c for c in chs if not NON_EEG_RE.search(c)]
            row["exact_64ch_order_match"] = bool(pure_64 == ref_64_chs)

    if subject_filter:
        s10_csv = out_root / "ds008104" / "table_s10_ds008104_channel_standardization_subset.csv"
    else:
        supp_dir = repo_root / "results" / "supplementary"
        supp_dir.mkdir(parents=True, exist_ok=True)
        s10_csv = supp_dir / "table_s10_ds008104_channel_standardization.csv"
    pd.DataFrame(s10_rows).to_csv(s10_csv, index=False)
    print(f"  [ds008104] Saved SI Table S10 channel audit -> {s10_csv}")


def run_preprocess_and_epoch(
    repo_root: Path,
    bids_root: Path,
    raw_work_dir: Path,
    datasets: Optional[List[str]] = None,
    subject_map: Optional[Dict[str, List[str]]] = None,
    overwrite: bool = False,
) -> None:
    ds_cfg, _ = load_configs(repo_root)
    target_ds = datasets if datasets else DATASET_ORDER
    subject_map = subject_map or {}

    for ds_name in target_ds:
        spec = ds_cfg["datasets"][ds_name]
        ds_dir = bids_root / ds_name
        sfilt = subject_map.get(ds_name)
        if ds_name == "ds003655":
            preprocess_and_epoch_ds003655(ds_dir, raw_work_dir, spec, sfilt, overwrite)
        elif ds_name == "ds003838":
            preprocess_and_epoch_ds003838(ds_dir, raw_work_dir, spec, sfilt, overwrite)
        elif ds_name == "ds005095":
            preprocess_and_epoch_ds005095(ds_dir, raw_work_dir, spec, sfilt, overwrite)
        elif ds_name == "ds006040":
            preprocess_and_epoch_ds006040(ds_dir, raw_work_dir, repo_root, spec, sfilt, overwrite)
        elif ds_name == "ds008104":
            preprocess_and_epoch_ds008104(ds_dir, raw_work_dir, repo_root, spec, sfilt, overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--raw-work-dir", type=Path, default=Path("raw_work"))
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_preprocess_and_epoch(
        args.repo_root.resolve(), args.bids_root.resolve(), args.raw_work_dir.resolve(),
        datasets=args.datasets, overwrite=args.overwrite,
    )
