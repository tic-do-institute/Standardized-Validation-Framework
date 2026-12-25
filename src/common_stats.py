#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared statistical modeling, numerical profile diagnostics, temporal-dependence helpers,
and data loading utilities for the consolidated RSOS analysis pipeline (v2.1.0-rsos).
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t, ttest_1samp
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLMParams

DATASET_ORDER = ["ds003655", "ds003838", "ds005095", "ds006040", "ds008104"]
METRICS: List[Tuple[str, str]] = [
    ("beta", "spectral_exponent"),
    ("LZC", "lzc"),
    ("SampEn", "sampen"),
]


def load_configs(repo_root: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ds_cfg = json.loads((repo_root / "config" / "datasets.json").read_text(encoding="utf-8"))
    an_cfg = json.loads((repo_root / "config" / "analysis.json").read_text(encoding="utf-8"))
    return ds_cfg, an_cfg


def normalize_subject_id(val: Any) -> str:
    s = re.sub(r"^sub-", "", str(val).strip(), flags=re.I)
    return s.zfill(3) if s.isdigit() else s


def resolve_derived_csv(ds_name: str, ds_cfg: Dict[str, Any], repo_root: Path, data_root: Path) -> Path:
    spec = ds_cfg["datasets"][ds_name]
    rel_path = Path(spec["derived_csv"])
    candidates = [
        repo_root / "derived_data" / rel_path.name,
        repo_root / "derived_data" / f"{ds_name}_locked_master.csv",
        data_root / rel_path,
        repo_root / rel_path,
    ]
    for p in candidates:
        if p.exists():
            return p
    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Derived master CSV for {ds_name} not found. Searched:\n  {searched}")


def load_locked_dataset(ds_name: str, ds_cfg: Dict[str, Any], repo_root: Path, data_root: Path) -> pd.DataFrame:
    spec = ds_cfg["datasets"][ds_name]
    csv_path = resolve_derived_csv(ds_name, ds_cfg, repo_root, data_root)
    df = pd.read_csv(csv_path)
    df["subject"] = df["subject"].astype(str).str.strip()
    time_col = spec["time_col"]
    df[time_col] = pd.to_numeric(df[time_col], errors="raise")
    if ds_name == "ds006040":
        df["run_norm"] = df["run_norm"].astype(str).str.strip()
        df["epoch_index"] = pd.to_numeric(df["epoch_index"], errors="raise").astype(int)
        df = df.sort_values(["subject", "run_norm", "epoch_index"]).reset_index(drop=True)
    else:
        df = df.sort_values(["subject", time_col]).reset_index(drop=True)
    return df


def zscore_series(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="raise").astype(float)
    sd = float(vals.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0.0:
        raise ValueError("Cannot standardize constant or non-finite series.")
    return (vals - float(vals.mean())) / sd


def eval_profile_fd(md: Any, mdf: Any, eps: float = 1e-5) -> Tuple[float, float]:
    """Central finite-difference profile gradient L-inf norm and profile Hessian max eigenvalue."""
    try:
        use_sqrt = bool(getattr(mdf, "use_sqrt", True))
        theta0 = np.asarray(mdf.params_object.get_packed(use_sqrt=use_sqrt, has_fe=False), dtype=float)
        p = len(theta0)
        if p == 0:
            return 0.0, float("nan")
        k_fe, k_re = md.k_fe, md.k_re
        k_vc = len(md.exog_vc.names) if md.exog_vc is not None else 0

        def eval_ll(th: np.ndarray) -> float:
            po = MixedLMParams.from_packed(th, k_fe, k_re, use_sqrt=use_sqrt, has_fe=False)
            if k_vc > 0 and (po.vcomp is None or len(po.vcomp) != k_vc):
                po.vcomp = th[-k_vc:] ** 2 if use_sqrt else np.maximum(th[-k_vc:], 1e-12)
            return float(md.loglike(po, profile_fe=True))

        f0 = eval_ll(theta0)
        grad = np.zeros(p, dtype=float)
        hess = np.zeros((p, p), dtype=float)
        for i in range(p):
            si = eps * max(1.0, abs(theta0[i]))
            tp, tm = theta0.copy(), theta0.copy()
            tp[i] += si
            tm[i] -= si
            fp, fm = eval_ll(tp), eval_ll(tm)
            grad[i] = (fp - fm) / (2.0 * si)
            hess[i, i] = (fp - 2.0 * f0 + fm) / (si ** 2)
            for j in range(i + 1, p):
                sj = eps * max(1.0, abs(theta0[j]))
                tpp, tpm, tmp, tmm = theta0.copy(), theta0.copy(), theta0.copy(), theta0.copy()
                tpp[i] += si; tpp[j] += sj
                tpm[i] += si; tpm[j] -= sj
                tmp[i] -= si; tmp[j] += sj
                tmm[i] -= si; tmm[j] -= sj
                hess[i, j] = hess[j, i] = (
                    eval_ll(tpp) - eval_ll(tpm) - eval_ll(tmp) + eval_ll(tmm)
                ) / (4.0 * si * sj)
        eigs = np.linalg.eigvalsh(hess)
        return float(np.max(np.abs(grad))), float(np.max(eigs))
    except Exception:
        return float("nan"), float("nan")


def check_admissibility(grad_linf: float, hess_max_eig: float, re_min_eig: float, an_cfg: Dict[str, Any]) -> bool:
    adm = an_cfg["mixedlm"]["admissibility"]
    return bool(
        np.isfinite(grad_linf)
        and np.isfinite(hess_max_eig)
        and np.isfinite(re_min_eig)
        and grad_linf < adm["max_grad_linf"]
        and hess_max_eig < adm["max_hess_eig"]
        and re_min_eig >= adm["min_re_eig"]
    )


def fit_rslmm_audited(
    df: pd.DataFrame,
    formula: str,
    an_cfg: Dict[str, Any],
    group_col: str = "subject",
    re_formula: str = "~time_z",
    target_term: str = "time_z",
    is_primary: bool = True,
    return_model: bool = False,
) -> Dict[str, Any]:
    ml_cfg = an_cfg["mixedlm"]
    reml = bool(ml_cfg["reml"])
    optimizers = list(ml_cfg["optimizers"])
    maxiter = int(ml_cfg["maxiter"])
    fd_eps = float(ml_cfg["fd_eps"])

    md = smf.mixedlm(formula, df, groups=df[group_col], re_formula=re_formula)
    best_mf = None
    best_opt = ""
    best_llf = -np.inf

    for opt in optimizers:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                mf = md.fit(reml=reml, method=opt, maxiter=maxiter, disp=False)
                if np.isfinite(mf.llf) and mf.llf > best_llf:
                    best_llf = float(mf.llf)
                    best_mf = mf
                    best_opt = opt
            except Exception:
                continue

    if best_mf is None:
        return {
            "coef": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan,
            "llf": np.nan, "grad_linf": np.nan, "hess_max_eig": np.nan, "re_min_eig": np.nan,
            "best_opt": "FAILED", "admissible": False,
            "decision": "NONCONVERGED" if is_primary else "NC",
            "model_fit": None,
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mf_pol = md.fit(start_params=best_mf.params_object, reml=reml, method="lbfgs", maxiter=maxiter, disp=False)
            if np.isfinite(mf_pol.llf) and mf_pol.llf >= best_llf - 1e-6:
                best_mf = mf_pol
                best_llf = float(mf_pol.llf)
                best_opt = f"{best_opt}+lbfgs"
        except Exception:
            pass

    grad_linf, hess_max_eig = eval_profile_fd(md, best_mf, eps=fd_eps)
    cov_re = np.asarray(best_mf.cov_re, dtype=float)
    re_min_eig = float(np.min(np.linalg.eigvalsh(cov_re))) if cov_re.size > 0 else np.nan
    admissible = check_admissibility(grad_linf, hess_max_eig, re_min_eig, an_cfg)

    ci = best_mf.conf_int().loc[target_term]
    decision = (
        ("ADOPT_PRIMARY" if admissible else "NONCONVERGED")
        if is_primary
        else ("Numerically admissible" if admissible else "NC")
    )

    out = {
        "coef": float(best_mf.params[target_term]),
        "se": float(best_mf.bse[target_term]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p": float(best_mf.pvalues[target_term]),
        "llf": float(best_mf.llf),
        "grad_linf": float(grad_linf),
        "hess_max_eig": float(hess_max_eig),
        "re_min_eig": float(re_min_eig),
        "best_opt": best_opt,
        "admissible": admissible,
        "decision": decision,
    }
    if return_model:
        out["model_fit"] = best_mf
        out["model_obj"] = md
    return out


def fit_rslmm_high_precision_polish(
    df: pd.DataFrame,
    formula: str,
    an_cfg: Dict[str, Any],
    group_col: str = "subject",
    re_formula: str = "~time_z",
    target_term: str = "time_z",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    ml_cfg = an_cfg["mixedlm"]
    reml = bool(ml_cfg["reml"])
    init_opts = list(ml_cfg["high_precision_optimizers"])
    maxiter = int(ml_cfg["high_precision_maxiter"])
    fd_eps = float(ml_cfg["fd_eps"])

    md = smf.mixedlm(formula, df, groups=df[group_col], re_formula=re_formula)
    records = []
    best_init = None
    best_llf = -np.inf

    for opt in init_opts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                mf = md.fit(reml=reml, method=opt, maxiter=maxiter, disp=False)
                g5, h5 = eval_profile_fd(md, mf, eps=fd_eps)
                re_e = float(np.min(np.linalg.eigvalsh(np.asarray(mf.cov_re, dtype=float))))
                ci = mf.conf_int().loc[target_term]
                records.append({
                    "stage": f"1_Init_{opt}", "llf": float(mf.llf),
                    "coef": float(mf.params[target_term]), "se": float(mf.bse[target_term]),
                    "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
                    "p": float(mf.pvalues[target_term]),
                    "grad_linf": g5, "hess_max_eig": h5, "re_min_eig": re_e,
                    "admissible": check_admissibility(g5, h5, re_e, an_cfg),
                })
                if np.isfinite(mf.llf) and mf.llf > best_llf:
                    best_llf = float(mf.llf)
                    best_init = mf
            except Exception:
                continue

    best_polish = None
    if best_init is not None:
        for pol in ["lbfgs", "bfgs", "powell"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    mf_p = md.fit(start_params=best_init.params_object, reml=reml, method=pol, maxiter=maxiter, disp=False)
                    g5, h5 = eval_profile_fd(md, mf_p, eps=fd_eps)
                    re_e = float(np.min(np.linalg.eigvalsh(np.asarray(mf_p.cov_re, dtype=float))))
                    ci = mf_p.conf_int().loc[target_term]
                    rec = {
                        "stage": f"2_Polish_{pol}", "llf": float(mf_p.llf),
                        "coef": float(mf_p.params[target_term]), "se": float(mf_p.bse[target_term]),
                        "ci_low": float(ci.iloc[0]), "ci_high": float(ci.iloc[1]),
                        "p": float(mf_p.pvalues[target_term]),
                        "grad_linf": g5, "hess_max_eig": h5, "re_min_eig": re_e,
                        "admissible": check_admissibility(g5, h5, re_e, an_cfg),
                    }
                    records.append(rec)
                    if rec["admissible"] and (best_polish is None or rec["grad_linf"] < best_polish["grad_linf"]):
                        best_polish = rec
                except Exception:
                    continue

    if best_polish is None and records:
        best_polish = min(records, key=lambda r: r["grad_linf"] if np.isfinite(r["grad_linf"]) else np.inf)
    return best_polish or {}, records


def compute_conditional_lag1_acf(resid: np.ndarray, group_keys: pd.Series) -> float:
    """
    Unweighted mean of within-series lag-1 Pearson autocorrelations of conditional residuals
    (computed separately within each participant for single-session cohorts, or within each run
    for multi-run cohorts, avoiding cross-series level contamination).
    """
    acfs: List[float] = []
    tmp = pd.DataFrame({"r": np.asarray(resid, dtype=float), "g": group_keys.values})
    for _, grp in tmp.groupby("g", sort=False):
        v = grp["r"].to_numpy(dtype=float)
        if len(v) >= 3 and np.std(v[:-1]) > 0.0 and np.std(v[1:]) > 0.0:
            acfs.append(float(np.corrcoef(v[:-1], v[1:])[0, 1]))
    return float(np.nanmean(acfs)) if acfs else float("nan")


def prais_winsten_subject_cluster_ar1(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    series_key_col: str,
    subject_col: str,
    rho: float,
) -> Dict[str, Any]:
    """
    Standard Prais-Winsten AR(1) pre-whitening applied separately within each ordered series
    (transforming BOTH the intercept column and the time predictor by sqrt(1 - rho^2) on row 0
    and (1 - rho) / (x_t - rho*x_{t-1}) on rows >= 1), solving OLS without an untransformed
    intercept, then aggregating equally across participants for subject-level inference.
    """
    w0 = float(np.sqrt(max(1.0 - rho ** 2, 1e-12)))
    series_slopes: Dict[str, List[float]] = {}

    for _, grp in df.groupby(series_key_col, sort=False):
        y = grp[y_col].to_numpy(dtype=float)
        x = grp[x_col].to_numpy(dtype=float)
        if len(y) < 3:
            continue
        X = np.column_stack([np.ones(len(y), dtype=float), x])
        y_pw = np.empty_like(y)
        X_pw = np.empty_like(X)
        y_pw[0] = w0 * y[0]
        X_pw[0, :] = w0 * X[0, :]
        y_pw[1:] = y[1:] - rho * y[:-1]
        X_pw[1:, :] = X[1:, :] - rho * X[:-1, :]
        beta_hat, _, _, _ = np.linalg.lstsq(X_pw, y_pw, rcond=None)
        subj = str(grp[subject_col].iloc[0])
        series_slopes.setdefault(subj, []).append(float(beta_hat[1]))

    subj_vals = np.array([float(np.mean(series_slopes[s])) for s in sorted(series_slopes)], dtype=float)
    n_subj = len(subj_vals)
    mean_c = float(np.mean(subj_vals))
    se_c = float(np.std(subj_vals, ddof=1) / np.sqrt(n_subj))
    t_crit = float(student_t.ppf(0.975, df=n_subj - 1))
    _, p_val = ttest_1samp(subj_vals, 0.0)
    return {
        "n_subjects": n_subj,
        "coef": mean_c,
        "se": se_c,
        "ci_low": float(mean_c - t_crit * se_c),
        "ci_high": float(mean_c + t_crit * se_c),
        "p": float(p_val),
        "rho_used": float(rho),
        "decision": "Prais-Winsten_AR1",
    }
