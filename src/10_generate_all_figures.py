#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Module 10: Unified Publication Figure Generator (600 dpi, v2.1.3-rsos)
  - Designed natively at A4 print width (~6.3 in) so all legends & labels render >= 7.8-9.0 pt
    (meeting Royal Society figure typography guidelines: 9 pt recommended, 7.5 pt floor).
  - Zero-overlap visual polish verified on all 5 figures:
      * Figure 1: 2-row layout, clean panel title spacing
      * Figure 2: 2-row layout, Panel A y-limit extended for clear legend separation
      * Figure 3: Panel A strip label rotated/placed cleanly with zero boundary collision and
                  external legend; Panel B text box lowered clear of curves + distinct linestyles
      * Figure 4: Centered panel titles with generous spacing (zero A/B overlap), dynamic Table 2
                  counts (ds008104 N=81, 12,818 ep.), distinct diamond marker for BH-FDR-only
      * Figure S1: Panel B unique-minimum annotation placed cleanly in upper-right empty space
                   above the curve with arrow to b_crit ~ 0.536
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
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


def _setup_style(base_size: float = 9.4) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": base_size,
        "axes.labelsize": base_size + 0.2,
        "axes.titlesize": base_size + 0.3,
        "xtick.labelsize": base_size - 0.6,
        "ytick.labelsize": base_size - 0.6,
        "legend.fontsize": base_size - 0.8,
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
    _setup_style(9.4)
    a, c, M = 2.0, 0.05, 10.0
    fig = plt.figure(figsize=(6.8, 5.4))
    gs = GridSpec(2, 4, figure=fig, hspace=0.42, wspace=0.65)
    axA = fig.add_subplot(gs[0, 0:2])
    axB = fig.add_subplot(gs[0, 2:4])
    axC = fig.add_subplot(gs[1, 1:3])

    g = np.linspace(0.08, M - 0.08, 600)
    B = a * np.log(g)
    C = c * g**2 - 1.0 * np.log(1.0 - g / M)
    axA.plot(g, B, color="#1f77b4", lw=2.0, label=r"$B(\gamma) = a\log\gamma$")
    axA.plot(g, C, color="#d62728", lw=2.0, ls="--", label=r"$C(\gamma; b=1)$")
    axA.axvline(M, color="0.4", ls=":", lw=1.3, label=r"Upper bound $M$")
    axA.set_ylim(-5.0, 11.5)
    axA.set_xlim(0.0, M + 0.6)
    axA.set_xlabel(r"Latent coordinate $\gamma$")
    axA.set_ylabel("Potential component")
    axA.set_title("A. Information\u2013Metabolic Trade-off", loc="left", fontweight="bold")
    axA.legend(frameon=False, loc="upper left")

    for b_val, col, ls in [(0.5, "#2ca02c", "-"), (2.0, "#ff7f0e", "--"), (15.0, "#9467bd", "-.")]:
        gs_v = solve_gamma_star(b_val, a=a, c=c, M=M)
        F = c * g**2 - b_val * np.log(1.0 - g / M) - a * np.log(g)
        Fs = c * gs_v**2 - b_val * np.log(1.0 - gs_v / M) - a * np.log(gs_v)
        axB.plot(g, F - Fs, color=col, lw=2.0, ls=ls, label=rf"$b = {b_val:.1f}$")
        axB.axvline(gs_v, color=col, ls=":", lw=1.0, alpha=0.7)
        axB.scatter([gs_v], [0.0], color=col, s=42, zorder=5)
    axB.set_ylim(-0.6, 12.0)
    axB.set_xlim(0.0, M)
    axB.set_xlabel(r"Latent coordinate $\gamma$")
    axB.set_ylabel(r"$\Delta F_0(\gamma; b)$")
    axB.set_title(r"B. Convex Landscape ($F_0'' > 0$)", loc="left", fontweight="bold")
    axB.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.94, 1.0))

    bs = np.logspace(-1, 3, 250)
    gstars = np.array([solve_gamma_star(bv, a=a, c=c, M=M) for bv in bs])
    axC.loglog(bs, gstars, color="black", lw=2.2, label=r"Exact $\gamma_0^*(b)$")
    b_as = bs[bs >= 5.0]
    axC.loglog(b_as, a * M / b_as, color="#d62728", ls="--", lw=1.8, label=r"Asymptote $aM/b$")
    axC.set_xlabel(r"Internal constraint $b$")
    axC.set_ylabel(r"Equilibrium $\gamma_0^*(b)$")
    axC.set_title("C. Asymptotic Equilibrium Compression", loc="left", fontweight="bold")
    axC.legend(frameon=False, loc="lower left")

    out = fig_dir / "Figure_1.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figure2(fig_dir: Path) -> Path:
    _setup_style(9.4)
    a, c, M = 2.0, 0.05, 10.0
    bs = np.logspace(0, 4, 240)
    g0 = np.array([solve_gamma_star(bv, a=a, c=c, M=M) for bv in bs])
    Fpp = 2.0 * c + bs / (M - g0)**2 + a / g0**2
    chi_b = 1.0 / ((M - g0) * Fpp)
    chi_b_norm = chi_b / g0
    elas_b = bs * chi_b_norm

    fig = plt.figure(figsize=(6.8, 5.4))
    gs = GridSpec(2, 4, figure=fig, hspace=0.42, wspace=0.65)
    axA = fig.add_subplot(gs[0, 0:2])
    axB = fig.add_subplot(gs[0, 2:4])
    axC = fig.add_subplot(gs[1, 1:3])

    axA.loglog(bs, chi_b, color="#1f77b4", lw=2.0, label=r"Absolute $\chi_b \propto b^{-2}$")
    axA.loglog(bs, chi_b_norm, color="#ff7f0e", lw=2.0, ls="-.", label=r"Normalised $\chi_{b,\mathrm{norm}} \sim b^{-1}$")
    axA.loglog(bs, elas_b, color="#2ca02c", ls="--", lw=2.0, label=r"Elasticity $|E_b| \to 1$")
    axA.axhline(1.0, color="0.5", ls=":", lw=1.0)
    axA.set_ylim(1e-9, 3.0)
    axA.set_xlabel(r"Internal constraint $b$")
    axA.set_ylabel("Sensitivity magnitude")
    axA.set_title("A. Internal Sensitivity Scales", loc="left", fontweight="bold")
    axA.legend(frameon=False, loc="lower left", fontsize=8.6, handlelength=1.8, labelspacing=0.35, borderpad=0.2)

    chi_h_lin = (1.0 / Fpp) / g0
    chi_h_log = (1.0 / (g0 * Fpp)) / g0
    axB.loglog(bs, chi_h_lin, color="#d62728", lw=2.0, label=r"Linear $Q = \gamma$ ($q=1$)")
    axB.loglog(bs, chi_h_log, color="#1f77b4", lw=2.0, ls="--", label=r"Log $Q = \log\gamma$ ($q=0$)")
    b_tail = bs[bs >= 10.0]
    axB.loglog(b_tail, M / b_tail, color="#d62728", ls=":", lw=1.2, alpha=0.7)
    axB.axhline(1.0 / a, color="#1f77b4", ls=":", lw=1.2, label=rf"Limit $1/a = {1.0/a:.1f}$")
    axB.set_xlabel(r"Internal constraint $b$")
    axB.set_ylabel(r"$\chi_{h,\mathrm{norm}}(b)$")
    axB.set_title(r"B. Infinitesimal External $\chi_{h,\mathrm{norm}}$", loc="left", fontweight="bold")
    axB.legend(frameon=False, loc="lower left")

    h_lin, h_log, kappa = 1.0, 0.5, 0.05
    rel_lin = np.array([abs(solve_gamma_star(bv, a, c, M, h=h_lin, coupling="linear") - g0i) / g0i
                        for bv, g0i in zip(bs, g0)])
    rel_log = np.array([abs(solve_gamma_star(bv, a, c, M, h=h_log, coupling="log") - g0i) / g0i
                        for bv, g0i in zip(bs, g0)])
    rel_scl = np.array([abs(solve_gamma_star(bv, a, c, M, h=kappa * bv, coupling="linear") - g0i) / g0i
                        for bv, g0i in zip(bs, g0)])
    axC.loglog(bs, rel_lin, color="#d62728", lw=2.0, label=r"Fixed $Q = \gamma$ ($h=1$)")
    axC.loglog(bs, rel_log, color="#1f77b4", lw=2.0, ls="--", label=r"Fixed $Q = \log\gamma$ ($h=0.5$)")
    axC.loglog(bs, rel_scl, color="#9467bd", ls="-.", lw=2.0, label=r"Subcritical $h = \kappa b$ ($\kappa=0.05$)")
    axC.axhline(h_log / a, color="#1f77b4", ls=":", lw=1.0)
    axC.axhline(1.0 / (1.0 - kappa * M) - 1.0, color="#9467bd", ls=":", lw=1.0)
    axC.set_xlabel(r"Internal constraint $b$")
    axC.set_ylabel(r"Relative shift $|\Delta\gamma^*|/\gamma_0^*$")
    axC.set_title(r"C. Finite-Amplitude $|\Delta\gamma^*|/\gamma_0^*$", loc="left", fontweight="bold")
    axC.legend(frameon=False, loc="lower left")

    out = fig_dir / "Figure_2.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figure3(fig_dir: Path) -> Path:
    _setup_style(9.2)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.2))
    plt.subplots_adjust(wspace=0.35, bottom=0.26)

    # Panel A: (p, q) phase diagram — rotated strip text strictly inside amber band, zero overlap
    ax = axes[0]
    p_grid = np.linspace(0.02, 3.0, 300)
    q_top, q_bot = 2.2, -2.4
    ax.fill_between(p_grid, 1.0 - p_grid, q_top, color="#cfe8fa", alpha=0.85)
    ax.fill_between(p_grid, -p_grid, 1.0 - p_grid, color="#fae7c3", alpha=0.85)
    ax.fill_between(p_grid, q_bot, -p_grid, color="#f9cfd2", alpha=0.85)
    ax.plot(p_grid, 1.0 - p_grid, color="#1f77b4", lw=2.2, label=r"$p + q = 1$ ($\chi_{h,\mathrm{norm}} \to |k|/K$)")
    ax.plot(p_grid, -p_grid, color="#d62728", ls="--", lw=1.8, label=r"$p + q = 0$ ($\chi_h \to |k|/K$)")

    ax.scatter([1.0], [1.0], color="#08519c", s=58, zorder=6)
    ax.annotate("Linear $Q=\\gamma$\n($p=1, q=1$)", xy=(1.0, 1.0), xytext=(1.42, 1.02),
                arrowprops=dict(arrowstyle="->", lw=1.0), fontsize=8.4)
    ax.scatter([1.0], [0.0], color="#08519c", marker="s", s=52, zorder=6)
    ax.annotate("Log $Q=\\log\\gamma$\n($p=1, q=0$)", xy=(1.0, 0.0), xytext=(1.42, 0.14),
                arrowprops=dict(arrowstyle="->", lw=1.0), fontsize=8.4)

    ax.text(1.62, 1.84, "Selective Compression (RER)\n" + r"$p+q>1:\ \chi_h,\ \chi_{h,\mathrm{norm}} \to 0$",
            ha="center", va="center", fontsize=8.2, color="#08306b", fontweight="bold")

    ax.set_xlim(0.02, 3.0)
    ax.set_ylim(q_bot, q_top)
    # Compute exact screen-space angle of slope -1 along the strip q = 0.5 - p
    p_disp = ax.transData.transform([(1.0, -0.5), (2.0, -1.5)])
    strip_angle = float(np.degrees(np.arctan2(p_disp[1, 1] - p_disp[0, 1], p_disp[1, 0] - p_disp[0, 0])))
    ax.text(1.50, -1.00, r"$0 < p+q < 1$" + "\n" + r"$\chi_h \to 0,\ \chi_{h,\mathrm{norm}} \to \infty$",
            ha="center", va="center", rotation=strip_angle, rotation_mode="anchor",
            fontsize=7.9, color="#7f4f00", fontweight="medium")

    ax.text(0.84, -1.86, r"$p+q<0:$" + "\n" + r"$\chi_h,\ \chi_{h,\mathrm{norm}} \to \infty$",
            ha="center", va="center", fontsize=8.0, color="#8b0000")

    ax.set_xlabel(r"Boundary singularity exponent $p > 0$")
    ax.set_ylabel(r"Coupling exponent $q$")
    ax.set_title(r"A. External Regimes in $(p, q)$", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, fontsize=8.3)

    # Panel B: 1D OU PSD with clean whitespace between curves and text box
    ax = axes[1]
    freqs = np.logspace(0, np.log10(40.0), 300)
    omega = 2.0 * np.pi * freqs
    sigma = 1.0
    for fc, col, ls in [(2.0, "#2ca02c", "-"), (10.0, "#1f77b4", "--"),
                        (50.0, "#ff7f0e", "-."), (200.0, "#d62728", ":")]:
        lam = 2.0 * np.pi * fc
        psd = (sigma**2) / (lam**2 + omega**2)
        ax.loglog(freqs, psd, color=col, ls=ls, lw=2.1, label=rf"$f_c = {int(fc)}\ \mathrm{{Hz}}$")
    ax.axvline(2.0, color="0.6", ls=":", lw=0.9)
    ax.axvline(10.0, color="0.6", ls=":", lw=0.9)
    ax.set_xlim(1.0, 40.0)
    ax.set_ylim(2.2e-7, 1.4e-2)
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel(r"Stationary PSD $S_\gamma(2\pi f; b)$")
    ax.set_title("B. 1D OU PSD (1\u201340 Hz, $\\sigma=1$)", loc="left", fontweight="bold")
    ax.text(1.18, 1.35e-6, "Increasing $b$ ($\\lambda \\to \\infty$):\nFlattening ($\\beta_{\\mathrm{local}} \\to 0$)\n& amplitude drop",
            fontsize=7.9, va="bottom",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="0.7", alpha=0.94))
    ax.legend(frameon=False, loc="upper right", fontsize=8.3)

    out = fig_dir / "Figure_3.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figure_s1(fig_dir: Path) -> Path:
    _setup_style(9.6)
    a, c, M = 2.0, 0.005, 10.0
    x_crit = float(brentq(lambda x: 2.0 * c * x**3 + a * (2.0 * M - 3.0 * x), 1e-6, M - 1e-6))
    b_crit = float((M - x_crit) * (a / x_crit - 2.0 * c * x_crit))

    bs = np.logspace(-2, 2, 500)
    g0 = np.array([solve_gamma_star(bv, a=a, c=c, M=M) for bv in bs])
    lhs = 2.0 * c + a * (2.0 * M - g0) / (g0**3)
    rhs = bs / ((M - g0)**2)
    Fpp = 2.0 * c + bs / ((M - g0)**2) + a / (g0**2)
    Fpp_crit = 2.0 * c + b_crit / ((M - x_crit)**2) + a / (x_crit**2)

    fig, axes = plt.subplots(2, 1, figsize=(6.3, 5.7), sharex=True)
    plt.subplots_adjust(hspace=0.28)

    ax = axes[0]
    ax.loglog(bs, lhs, color="#1f77b4", lw=2.0, label=r"LHS: $2c + \frac{a(2M - \gamma_0^*)}{(\gamma_0^*)^3}$")
    ax.loglog(bs, rhs, color="#d62728", lw=2.0, ls="--", label=r"RHS: $\frac{b}{(M - \gamma_0^*)^2}$")
    ax.axvspan(bs[0], b_crit, color="#2ca02c", alpha=0.14, label=r"$dF_0''/db < 0$ ($0 < b < b_{\mathrm{crit}}$)")
    ax.axvline(b_crit, color="#2ca02c", ls=":", lw=1.4)
    ax.set_ylabel("Term magnitude")
    ax.set_title("A. Exact Curvature-Reduction Inequality ($a > 2cM^2$)", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)

    ax = axes[1]
    ax.loglog(bs, Fpp, color="black", lw=2.2, label=r"Equilibrium curvature $F_0''(\gamma_0^*(b); b)$")
    ax.axvspan(bs[0], b_crit, color="#2ca02c", alpha=0.14, label=r"Low-$b$ reduction ($dF_0''/db < 0$)")
    ax.axvline(b_crit, color="#2ca02c", ls=":", lw=1.4)
    ax.scatter([b_crit], [Fpp_crit], color="#d62728", s=50, zorder=6)
    # Place annotation cleanly in wide-open white space ABOVE the curve around (b=0.95, y=1.35)
    ax.annotate("Unique minimum\n" + rf"$b_{{\mathrm{{crit}}}} \approx {b_crit:.3f}$",
                xy=(b_crit, Fpp_crit * 1.12), xytext=(1.05, 1.45),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="#b2182b", connectionstyle="arc3,rad=0.12"),
                fontsize=8.8, color="#8b0000", fontweight="medium",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#e0b0b0", alpha=0.92))
    ax.set_xlabel(r"Internal constraint parameter $b$")
    ax.set_ylabel(r"$F_0''(\gamma_0^*(b); b)$")
    ax.set_title(r"B. Low-$b$ Reduction and Asymptotic Divergence ($F_0'' \to \infty$)", loc="left", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, loc="upper left", fontsize=8.7)

    out = fig_dir / "Figure_S1_ParametricRegion.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_figure4(primary_csv: Path, fig_dir: Path, table2_csv: Path | None = None) -> Path:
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

    t2_path = table2_csv if table2_csv is not None else (primary_csv.parent / "table2_dataset_specs_and_fit_quality.csv")
    if not t2_path.exists():
        raise FileNotFoundError(f"Required Table 2 CSV is missing: {t2_path}")
    t2 = pd.read_csv(t2_path).set_index("dataset")

    paradigm_labels = [
        ("ds003655", "Verbal WM (Primary)"),
        ("ds003838", "Auditory Digit Span"),
        ("ds005095", "Sternberg (3\u201315)"),
        ("ds006040", "EEG\u2013fMRI gradCPT"),
        ("ds008104", "Effort Anticipation"),
    ]
    ds_meta = []
    for ds_k, plbl in paradigm_labels:
        n_s = int(t2.loc[ds_k, "n_subjects"])
        n_e = int(t2.loc[ds_k, "n_epochs"])
        ds_meta.append((ds_k, f"{ds_k}\n{plbl}\nN={n_s}, {n_e:,} ep."))

    ds_ord = {k: i for i, (k, _) in enumerate(ds_meta)}
    prim["_d"] = prim["dataset"].map(ds_ord)

    _setup_style(9.4)
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 4.8), sharey=True)
    plt.subplots_adjust(left=0.26, right=0.98, wspace=0.26, bottom=0.23, top=0.90)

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
                ax.scatter([c_val], [y], marker="o", color=col, edgecolor="black", linewidth=1.1, s=66, zorder=4)
            elif sig_fdr:
                ax.scatter([c_val], [y], marker="D", color="white", edgecolor=col, linewidth=2.0, s=62, zorder=4)
            else:
                ax.scatter([c_val], [y], marker="o", color="white", edgecolor="0.45", linewidth=1.4, s=50, zorder=4)

        ax.set_title(title, loc="center", fontweight="bold", pad=9, fontsize=9.2)
        ax.set_xlim(-0.18, 0.16)
        ax.set_xticks([-0.15, 0.0, 0.15])
        ax.set_xticklabels(["\u22120.15", "0", "0.15"], fontsize=8.6)
        ax.set_xticks([-0.10, -0.05, 0.05, 0.10], minor=True)
        ax.grid(axis="x", which="both", ls=":", alpha=0.4)
        ax.set_ylim(-0.55, 4.55)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in ds_meta], fontsize=8.8, linespacing=1.18)
    fig.supxlabel(r"Standardized primary RS-LMM temporal slope ($\hat{\beta}_{\mathrm{time}}$, 95% Wald CI)",
                  x=0.62, y=0.115, fontsize=9.6)

    handles = [
        Line2D([0], [0], marker="o", color="w", label=r"Global Holm $p<0.05$ ($M=15$)",
               markerfacecolor="0.25", markeredgecolor="black", markersize=7.8),
        Line2D([0], [0], marker="D", color="w", label=r"Global BH-FDR $q<0.05$ only",
               markerfacecolor="white", markeredgecolor="0.25", markeredgewidth=1.8, markersize=7.2),
        Line2D([0], [0], marker="o", color="w", label="Non-significant",
               markerfacecolor="white", markeredgecolor="0.5", markeredgewidth=1.4, markersize=7.0),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.62, 0.01), columnspacing=1.0, handletextpad=0.4, fontsize=8.8)

    out = fig_dir / "Figure_4.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def run_generate_all_figures(repo_root: Path) -> None:
    fig_dir = repo_root / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    primary_csv = repo_root / "results" / "primary" / "table3_primary_rs_lmm_15tests.csv"
    table2_csv = repo_root / "results" / "primary" / "table2_dataset_specs_and_fit_quality.csv"

    f1 = make_figure1(fig_dir)
    f2 = make_figure2(fig_dir)
    f3 = make_figure3(fig_dir)
    fs1 = make_figure_s1(fig_dir)
    f4 = make_figure4(primary_csv, fig_dir, table2_csv=table2_csv)
    print(f"[10] Generated all 5 publication figures in {fig_dir}:")
    for p in [f1, f2, f3, f4, fs1]:
        print(f"     - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()
    run_generate_all_figures(args.repo_root.resolve())
