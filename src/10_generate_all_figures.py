#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 10: Unified Publication Figure Generator (600 dpi)
  - Figure 1: Baseline strictly convex potential and asymptotic equilibrium compression
  - Figure 2: Scale-dependent internal sensitivity and selective external perturbation responses
  - Figure 3: Perturbation-class phase diagram in (p, q) and 1D OU fixed-band spectral flattening
  - Figure 4: High-readability cross-dataset forest plot strictly reading generated primary CSV
              (NO hardcoded fallback values; raises FileNotFoundError if input CSV is missing)
  - Figure S1: Exact intermediate curvature-reduction inequality and non-monotonic crossover
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "mathtext.fontset": "stixsans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def solve_gamma_star(b: float, a: float = 2.0, c: float = 0.05, M: float = 10.0,
                     h: float = 0.0, coupling: str = "linear") -> float:
    """Solve F'(gamma; b, h) = 0 on (0, M) by exact bracketed root finding."""
    if coupling == "linear":
        def fprime(g: float) -> float:
            return 2.0 * c * g + b / (M - g) - a / g - h
    elif coupling == "log":
        a_eff = a + h
        if a_eff <= 0.0:
            raise ValueError("a + h must be strictly positive for logarithmic coupling.")
        def fprime(g: float) -> float:
            return 2.0 * c * g + b / (M - g) - a_eff / g
    else:
        raise ValueError(f"Unknown coupling: {coupling}")
    return float(brentq(fprime, 1e-12, M - 1e-12, xtol=1e-14, rtol=1e-13))


def make_figure1(fig_dir: Path) -> Path:
    _setup_style()
    a, c, M = 2.0, 0.05, 10.0
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    plt.subplots_adjust(wspace=0.30)

    # Panel A
    g = np.linspace(0.08, M - 0.08, 600)
    B = a * np.log(g)
    C = c * g**2 - 1.0 * np.log(1.0 - g / M)
    ax = axes[0]
    ax.plot(g, B, color="#1f77b4", lw=1.8, label=r"$B(\gamma) = a\log\gamma$")
    ax.plot(g, C, color="#d62728", lw=1.8, label=r"$C(\gamma; b=1)$")
    ax.axvline(M, color="0.4", ls=":", lw=1.2, label=r"Upper bound $M$")
    ax.set_ylim(-5, 11)
    ax.set_xlim(0, M + 0.6)
    ax.set_xlabel(r"Latent coordinate $\gamma$")
    ax.set_ylabel("Potential component")
    ax.set_title("A. Information\u2013Metabolic Trade-off", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")

    # Panel B
    ax = axes[1]
    for b_val, col in [(0.5, "#2ca02c"), (2.0, "#ff7f0e"), (15.0, "#9467bd")]:
        gs = solve_gamma_star(b_val, a=a, c=c, M=M)
        F = c * g**2 - b_val * np.log(1.0 - g / M) - a * np.log(g)
        Fs = c * gs**2 - b_val * np.log(1.0 - gs / M) - a * np.log(gs)
        ax.plot(g, F - Fs, color=col, lw=1.8, label=rf"$b = {b_val:.1f}$")
        ax.axvline(gs, color=col, ls="--", lw=0.9, alpha=0.6)
        ax.scatter([gs], [0.0], color=col, s=36, zorder=5)
    ax.set_ylim(-0.6, 12.0)
    ax.set_xlim(0, M)
    ax.set_xlabel(r"Latent coordinate $\gamma$")
    ax.set_ylabel(r"$\Delta F_0(\gamma; b)$")
    ax.set_title(r"B. Strictly Convex Landscape ($F_0'' > 0$)", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")

    # Panel C
    ax = axes[2]
    bs = np.logspace(-1, 3, 250)
    gstars = np.array([solve_gamma_star(bv, a=a, c=c, M=M) for bv in bs])
    ax.loglog(bs, gstars, color="black", lw=2.0, label=r"Exact $\gamma_0^*(b)$")
    b_as = bs[bs >= 5.0]
    ax.loglog(b_as, a * M / b_as, color="#d62728", ls="--", lw=1.5, label=r"Asymptote $aM/b$")
    ax.set_xlabel(r"Internal constraint $b$")
    ax.set_ylabel(r"Equilibrium $\gamma_0^*(b)$")
    ax.set_title("C. Asymptotic Equilibrium Compression", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower left")

    out = fig_dir / "Figure_1.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figure2(fig_dir: Path) -> Path:
    _setup_style()
    a, c, M = 2.0, 0.05, 10.0
    bs = np.logspace(0, 4, 240)
    g0 = np.array([solve_gamma_star(bv, a=a, c=c, M=M) for bv in bs])
    Fpp = 2.0 * c + bs / (M - g0)**2 + a / g0**2
    chi_b = 1.0 / ((M - g0) * Fpp)
    chi_b_norm = chi_b / g0
    elas_b = bs * chi_b_norm

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    plt.subplots_adjust(wspace=0.32)

    # Panel A
    ax = axes[0]
    ax.loglog(bs, chi_b, color="#1f77b4", lw=1.8, label=r"Absolute $\chi_b \sim b^{-2}$")
    ax.loglog(bs, chi_b_norm, color="#ff7f0e", lw=1.8, label=r"Normalized $\chi_{b,\mathrm{norm}} \sim b^{-1}$")
    ax.loglog(bs, elas_b, color="#2ca02c", ls="--", lw=1.8, label=r"Elasticity $|E_b| \to 1$")
    ax.axhline(1.0, color="0.5", ls=":", lw=1.0)
    ax.set_xlabel(r"Internal constraint $b$")
    ax.set_ylabel("Sensitivity magnitude")
    ax.set_title("A. Internal Sensitivity Scales", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower left")

    # Panel B
    ax = axes[1]
    chi_h_lin = (1.0 / Fpp) / g0
    chi_h_log = (1.0 / (g0 * Fpp)) / g0
    ax.loglog(bs, chi_h_lin, color="#d62728", lw=1.8, label=r"Linear $Q = \gamma$ ($q=1$)")
    ax.loglog(bs, chi_h_log, color="#1f77b4", lw=1.8, label=r"Log $Q = \log\gamma$ ($q=0$)")
    b_tail = bs[bs >= 10.0]
    ax.loglog(b_tail, M / b_tail, color="#d62728", ls="--", lw=1.0, alpha=0.6)
    ax.axhline(1.0 / a, color="#1f77b4", ls=":", lw=1.1, label=rf"Limit $1/a = {1.0/a:.1f}$")
    ax.set_xlabel(r"Internal constraint $b$")
    ax.set_ylabel(r"$\chi_{h,\mathrm{norm}}(b)$")
    ax.set_title(r"B. Infinitesimal External $\chi_{h,\mathrm{norm}}$", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower left")

    # Panel C
    ax = axes[2]
    h_lin, h_log, kappa = 1.0, 0.5, 0.05
    rel_lin = np.array([abs(solve_gamma_star(bv, a, c, M, h=h_lin, coupling="linear") - g0i) / g0i
                        for bv, g0i in zip(bs, g0)])
    rel_log = np.array([abs(solve_gamma_star(bv, a, c, M, h=h_log, coupling="log") - g0i) / g0i
                        for bv, g0i in zip(bs, g0)])
    rel_scl = np.array([abs(solve_gamma_star(bv, a, c, M, h=kappa * bv, coupling="linear") - g0i) / g0i
                        for bv, g0i in zip(bs, g0)])
    ax.loglog(bs, rel_lin, color="#d62728", lw=1.8, label=r"Fixed $Q = \gamma$ ($h=1$)")
    ax.loglog(bs, rel_log, color="#1f77b4", lw=1.8, label=r"Fixed $Q = \log\gamma$ ($h=0.5$)")
    ax.loglog(bs, rel_scl, color="#9467bd", ls="-.", lw=1.8, label=r"Scaled $h = \kappa b$ ($\kappa=0.05$)")
    ax.axhline(h_log / a, color="#1f77b4", ls=":", lw=1.0)
    ax.axhline(1.0 / (1.0 - kappa * M) - 1.0, color="#9467bd", ls=":", lw=1.0)
    ax.set_xlabel(r"Internal constraint $b$")
    ax.set_ylabel(r"Relative shift $|\Delta\gamma^*|/\gamma_0^*$")
    ax.set_title(r"C. Finite-Amplitude $|\Delta\gamma^*|/\gamma_0^*$", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower left")

    out = fig_dir / "Figure_2.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figure3(fig_dir: Path) -> Path:
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    plt.subplots_adjust(wspace=0.30)

    # Panel A: (p, q) phase diagram
    ax = axes[0]
    p_grid = np.linspace(0.02, 3.0, 300)
    q_top = 2.2
    q_bot = -2.4
    ax.fill_between(p_grid, 1.0 - p_grid, q_top, color="#cfe8fa", alpha=0.85)
    ax.fill_between(p_grid, -p_grid, 1.0 - p_grid, color="#fae7c3", alpha=0.85)
    ax.fill_between(p_grid, q_bot, -p_grid, color="#f9cfd2", alpha=0.85)
    ax.plot(p_grid, 1.0 - p_grid, color="#1f77b4", lw=2.0, label=r"$p + q = 1$ ($\chi_{h,\mathrm{norm}} \to |k|/K$)")
    ax.plot(p_grid, -p_grid, color="#d62728", ls="--", lw=1.6, label=r"$p + q = 0$ ($\chi_h \to |k|/K$)")

    ax.scatter([1.0], [1.0], color="#08519c", s=55, zorder=6)
    ax.annotate("Linear $Q=\\gamma$\n($p=1, q=1$)", xy=(1.0, 1.0), xytext=(1.35, 1.15),
                arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=7.6)
    ax.scatter([1.0], [0.0], color="#08519c", marker="s", s=50, zorder=6)
    ax.annotate("Log $Q=\\log\\gamma$\n($p=1, q=0$)", xy=(1.0, 0.0), xytext=(1.40, 0.25),
                arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=7.6)

    ax.text(1.85, 1.85, "Selective Compression (RER)\n" + r"$p+q>1: \chi_h \to 0,\; \chi_{h,\mathrm{norm}} \to 0$",
            ha="center", va="center", fontsize=7.6, color="#08306b", fontweight="bold")
    ax.text(1.40, -0.82, r"$0 < p+q < 1$" + "\n" + r"$\chi_h \to 0,\; \chi_{h,\mathrm{norm}} \to \infty$",
            ha="center", va="center", fontsize=7.2, color="#7f4f00")
    ax.text(0.85, -1.85, r"$p+q<0: \chi_h, \chi_{h,\mathrm{norm}} \to \infty$",
            ha="center", va="center", fontsize=7.2, color="#8b0000")

    ax.set_xlim(0.02, 3.0)
    ax.set_ylim(q_bot, q_top)
    ax.set_xlabel(r"Boundary singularity exponent $p > 0$")
    ax.set_ylabel(r"Coupling exponent $q$")
    ax.set_title(r"A. External Perturbation Regimes in $(p, q)$", loc="left", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right", fontsize=7.0)

    # Panel B: 1D OU PSD
    ax = axes[1]
    freqs = np.logspace(0, np.log10(40.0), 300)
    omega = 2.0 * np.pi * freqs
    sigma = 1.0
    for fc, col in [(2.0, "#2ca02c"), (10.0, "#1f77b4"), (50.0, "#ff7f0e"), (200.0, "#d62728")]:
        lam = 2.0 * np.pi * fc
        psd = (sigma**2) / (lam**2 + omega**2)
        ax.loglog(freqs, psd, color=col, lw=1.8, label=rf"$f_c = \lambda/2\pi = {int(fc)}\ \mathrm{{Hz}}$")
    ax.axvline(2.0, color="0.6", ls=":", lw=0.8)
    ax.axvline(10.0, color="0.6", ls=":", lw=0.8)
    ax.set_xlim(1.0, 40.0)
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel(r"Stationary PSD $S_\gamma(2\pi f; b)$")
    ax.set_title("B. 1D OU PSD in Fixed 1\u201340 Hz Band", loc="left", fontweight="bold")
    ax.text(1.2, 3.5e-6, "Increasing $b$ ($\\lambda \\to \\infty$):\nFixed-band flattening ($\\beta_{\\mathrm{local}} \\to 0$)\n& amplitude attenuation",
            fontsize=7.3, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.7", alpha=0.9))
    ax.legend(frameon=False, loc="upper right")

    out = fig_dir / "Figure_3.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figure_s1(fig_dir: Path) -> Path:
    _setup_style()
    a, c, M = 2.0, 0.005, 10.0
    bs = np.logspace(-2, 2, 400)
    g0 = np.array([solve_gamma_star(bv, a=a, c=c, M=M) for bv in bs])
    lhs = 2.0 * c + a * (2.0 * M - g0) / (g0**3)
    rhs = bs / ((M - g0)**2)
    Fpp = 2.0 * c + bs / ((M - g0)**2) + a / (g0**2)
    mask = lhs < rhs
    b_lo, b_hi = bs[mask][0], bs[mask][-1]

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.4), sharex=True)
    plt.subplots_adjust(hspace=0.22)

    ax = axes[0]
    ax.loglog(bs, lhs, color="#1f77b4", lw=1.8, label=r"LHS: $2c + \frac{a(2M - \gamma_0^*)}{(\gamma_0^*)^3}$")
    ax.loglog(bs, rhs, color="#d62728", lw=1.8, label=r"RHS: $\frac{b}{(M - \gamma_0^*)^2}$")
    ax.axvspan(b_lo, b_hi, color="#2ca02c", alpha=0.15, label=r"$dF_0''/db < 0$ window")
    ax.set_ylabel("Term magnitude")
    ax.set_title("A. Exact Curvature-Reduction Inequality", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    ax.loglog(bs, Fpp, color="black", lw=2.0, label=r"Equilibrium curvature $F_0''(\gamma_0^*(b); b)$")
    ax.axvspan(b_lo, b_hi, color="#2ca02c", alpha=0.15, label=r"Intermediate reduction ($dF_0''/db < 0$)")
    ax.set_xlabel(r"Internal constraint parameter $b$")
    ax.set_ylabel(r"$F_0''(\gamma_0^*(b); b)$")
    ax.set_title(r"B. Non-Monotonic Crossover Prior to Asymptotic Divergence ($F_0'' \to \infty$)", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")

    out = fig_dir / "Figure_S1_ParametricRegion.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figure4(primary_csv: Path, fig_dir: Path) -> Path:
    """
    Generate high-readability Figure 4 strictly from the computed primary RS-LMM CSV.
    No hardcoded fallback values are permitted.
    """
    if not primary_csv.exists():
        raise FileNotFoundError(
            f"Required primary RS-LMM results CSV is missing: {primary_csv}. "
            "Run Module 05 (05_primary_rs_lmm.py) before generating Figure 4."
        )

    prim = pd.read_csv(primary_csv)
    required_cols = {"dataset", "metric", "coef", "ci_low", "ci_high", "q_fdr_15", "p_holm_15", "decision"}
    missing = required_cols - set(prim.columns)
    if missing:
        raise ValueError(f"Primary CSV missing required columns for Figure 4: {sorted(missing)}")
    if len(prim) != 15:
        raise ValueError(f"Expected 15 primary test rows in {primary_csv}, found {len(prim)}")
    if not (prim["decision"] == "ADOPT_PRIMARY").all():
        raise ValueError("One or more primary models did not achieve ADOPT_PRIMARY status.")

    ds_meta = [
        ("ds003655", "ds003655\nVisual VWM (Primary)\nN=156, 18,719 ep."),
        ("ds003838", "ds003838\nAuditory Digit Span\nN=65, 7,008 ep."),
        ("ds005095", "ds005095\nSternberg (3\u201315)\nN=48, 9,590 ep."),
        ("ds006040", "ds006040\nEEG\u2013fMRI gradCPT\nN=26, 5,256 ep."),
        ("ds008104", "ds008104\nEffort Anticipation\nN=80, 12,658 ep."),
    ]
    ds_ord = {k: i for i, (k, _) in enumerate(ds_meta)}
    prim["_d"] = prim["dataset"].map(ds_ord)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.2,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.6,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.6,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "mathtext.fontset": "stixsans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 4.7), sharey=True)
    plt.subplots_adjust(left=0.25, right=0.98, wspace=0.20, bottom=0.22, top=0.91)

    metrics_cfg = [
        ("beta", r"A. Spectral Exponent ($\beta$)", "#d62728"),
        ("LZC", "B. Lempel\u2013Ziv (LZC)", "#1f77b4"),
        ("SampEn", "C. Sample Entropy", "#2ca02c"),
    ]
    y_pos = np.arange(len(ds_meta))[::-1]

    for ax, (m_key, title, col) in zip(axes, metrics_cfg):
        sub = prim[prim["metric"] == m_key].sort_values("_d")
        ax.axvline(0.0, color="0.35", ls="--", lw=1.1, zorder=1)
        for idx_row, (_, r) in enumerate(sub.iterrows()):
            y = y_pos[idx_row]
            c_val, lo, hi = float(r["coef"]), float(r["ci_low"]), float(r["ci_high"])
            sig_holm = float(r["p_holm_15"]) < 0.05
            sig_fdr = float(r["q_fdr_15"]) < 0.05

            ax.errorbar(
                c_val, y, xerr=[[c_val - lo], [hi - c_val]], fmt="none",
                ecolor=col if sig_fdr else "0.45", elinewidth=2.0, capsize=3.8, zorder=3,
            )
            if sig_holm:
                ax.scatter([c_val], [y], color=col, edgecolor="black", linewidth=1.1, s=62, zorder=4)
            elif sig_fdr:
                ax.scatter([c_val], [y], color="white", edgecolor=col, linewidth=2.0, s=62, zorder=4)
            else:
                ax.scatter([c_val], [y], color="white", edgecolor="0.45", linewidth=1.4, s=52, zorder=4)

        ax.set_title(title, loc="left", fontweight="bold", pad=8)
        ax.set_xlim(-0.18, 0.16)
        ax.set_xticks([-0.15, -0.05, 0.05, 0.15])
        ax.grid(axis="x", ls=":", alpha=0.4)
        ax.set_ylim(-0.55, 4.55)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in ds_meta], fontsize=8.8, linespacing=1.18)
    fig.supxlabel(r"Standardized primary RS-LMM temporal slope ($\hat{\beta}_{\mathrm{time}}$, 95% Wald CI)",
                  x=0.615, y=0.11, fontsize=9.6)

    handles = [
        Line2D([0], [0], marker="o", color="w", label=r"Global Holm $p<0.05$ ($M=15$)",
               markerfacecolor="0.25", markeredgecolor="black", markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label=r"Global BH-FDR $q<0.05$ only",
               markerfacecolor="white", markeredgecolor="0.25", markeredgewidth=1.8, markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="Non-significant",
               markerfacecolor="white", markeredgecolor="0.5", markeredgewidth=1.4, markersize=7.0),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.615, 0.01), columnspacing=1.1, handletextpad=0.4, fontsize=8.6)

    out = fig_dir / "Figure_4.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def run_generate_all_figures(repo_root: Path) -> None:
    fig_dir = repo_root / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    primary_csv = repo_root / "results" / "primary" / "table3_primary_rs_lmm_15tests.csv"

    f1 = make_figure1(fig_dir)
    f2 = make_figure2(fig_dir)
    f3 = make_figure3(fig_dir)
    fs1 = make_figure_s1(fig_dir)
    f4 = make_figure4(primary_csv, fig_dir)
    print(f"[10] Generated all 5 publication figures in {fig_dir}:")
    for p in [f1, f2, f3, f4, fs1]:
        print(f"     - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()
    run_generate_all_figures(args.repo_root.resolve())
