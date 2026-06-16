#!/usr/bin/env python3
"""
Generate publication-ready manuscript figures for the BH 140 multi-survey validation paper.

Expected input package layout
-----------------------------
This script is designed for the DOI/repository package
"BH140_multi_survey_validation_v1.0". It reads processed CSV/JSON products and writes
figure files matching the LaTeX manuscript placeholders:

  figures/BH140_workflow_and_claim_gates.pdf
  figures/gaia_members_sky.png
  figures/gaia_cmd.png
  figures/threshold_stability_r1_r2.png
  figures/bootstrap_control_rayleigh_R1.png
  figures/bootstrap_control_axial_R2.png
  figures/hst_mass_function_diagnostic.png

For each figure it also writes a PDF copy.

Usage
-----
From the package root:
    python code/make_bh140_manuscript_figures.py --package-dir .

From any folder:
    python make_bh140_manuscript_figures.py \
        --package-dir "C:/Users/USER/Desktop/BH_140/BH140_multi_survey_validation_v1.0"

Notes for manuscript use
------------------------
* The figures are diagnostic/validation figures. They should not be described as
  proving a confirmed tidal tail or radial mass segregation.
* The HST/MGCS mass-function figure represents a central lower-main-sequence
  mass-function diagnostic. The present valid mass-assigned sample does not populate
  the outer HST radial bin.
* The MIST isochrone shown is the baseline package input. Scientific interpretation
  should include reddening, age, and metallicity sensitivity tests.
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.ticker import MaxNLocator


# -----------------------------
# General plotting configuration
# -----------------------------

DPI = 300
plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return pd.read_csv(path, **kwargs)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, out_base: Path, also_pdf: bool = True, also_png: bool = True) -> None:
    """Save a figure using manuscript-friendly whitespace."""
    ensure_dir(out_base.parent)
    if also_png:
        fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=DPI)
    if also_pdf:
        fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def finite(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out = out[np.isfinite(out[c])]
    return out


def nearest_existing(paths: Iterable[Path]) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("None of the candidate paths exist:\n" + "\n".join(str(p) for p in paths))


# -----------------------------
# Figure 1: workflow diagram
# -----------------------------


def draw_box(ax: plt.Axes, xy: Tuple[float, float], wh: Tuple[float, float], text: str,
             fontsize: int = 9, face: str = "white", lw: float = 1.1) -> None:
    x, y = xy
    w, h = wh
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.035",
        linewidth=lw,
        edgecolor="black",
        facecolor=face,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, textwrap.fill(text, 28), ha="center", va="center", fontsize=fontsize)


def draw_arrow(ax: plt.Axes, start: Tuple[float, float], end: Tuple[float, float]) -> None:
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops=dict(arrowstyle="->", linewidth=1.1, shrinkA=2, shrinkB=2, color="black"),
    )


def figure_workflow(package_dir: Path, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Layer boxes
    draw_box(ax, (0.05, 0.78), (0.20, 0.12), "Gaia DR3 field\nquality cuts + anchored membership", face="#f5f5f5")
    draw_box(ax, (0.40, 0.78), (0.20, 0.12), "High-probability BH 140 members\nN = 3978", face="#f5f5f5")
    draw_box(ax, (0.73, 0.78), (0.22, 0.12), "Membership sanity\nPM/parallax offsets pass", face="#f5f5f5")

    draw_box(ax, (0.05, 0.54), (0.23, 0.13), "Outer angular diagnostics\nRayleigh R1 + axial R2", face="white")
    draw_box(ax, (0.38, 0.54), (0.24, 0.13), "12 matched Gaia controls\n120000 bootstrap draws", face="white")
    draw_box(ax, (0.72, 0.54), (0.23, 0.13), "Allowed outer claim\nstrong control-supported candidate", face="white")

    draw_box(ax, (0.05, 0.30), (0.23, 0.13), "HST/MGCS ACS/WFC\nF606W + F814W photometry", face="#f5f5f5")
    draw_box(ax, (0.38, 0.30), (0.24, 0.13), "Artificial-star completeness\n+ MIST ACS/WFC isochrone", face="#f5f5f5")
    draw_box(ax, (0.72, 0.30), (0.23, 0.13), "Allowed HST claim\ncentral MF diagnostic only", face="#f5f5f5")

    draw_box(ax, (0.05, 0.08), (0.23, 0.12), "WINERED table\ncoordinate/RV cleaning", face="white")
    draw_box(ax, (0.38, 0.08), (0.24, 0.12), "Gaia source-level crossmatch\n7 matched sources", face="white")
    draw_box(ax, (0.72, 0.08), (0.23, 0.12), "Phase-space context\nno full orbit-tail claim", face="white")

    # Arrows horizontal
    for y in [0.84, 0.605, 0.365, 0.14]:
        draw_arrow(ax, (0.25, y), (0.40, y))
        draw_arrow(ax, (0.62, y), (0.72, y))

    # Vertical integration arrow
    draw_arrow(ax, (0.84, 0.78), (0.84, 0.67))
    draw_arrow(ax, (0.84, 0.54), (0.84, 0.43))
    draw_arrow(ax, (0.84, 0.30), (0.84, 0.20))

    ax.text(0.5, 0.965, "BH 140 multi-survey validation workflow and claim gates",
            ha="center", va="center", fontsize=14, fontweight="bold")
    ax.text(0.5, 0.01,
            "Claim discipline: candidate outer tidal structure; central HST mass-function diagnostic; source-level spectroscopic validation; no confirmed tidal tail or radial mass-segregation claim.",
            ha="center", va="bottom", fontsize=8)

    save_figure(fig, fig_dir / "BH140_workflow_and_claim_gates", also_pdf=True, also_png=True)


# -----------------------------
# Figure 2: Gaia membership overview
# -----------------------------


def figure_gaia_membership(package_dir: Path, fig_dir: Path, max_parent_cmd: int = 80000) -> None:
    members = read_csv(package_dir / "data/processed/gaia_membership/gaia_primary_members.csv")
    parent_path = package_dir / "data/processed/gaia_membership/gaia_dr3_with_membership.csv.gz"
    summary = read_json(package_dir / "results/membership/membership_structural_summary.json")

    # Sky distribution
    sky = finite(members, ["x_deg", "y_deg", "p_mem"])
    r50 = float(summary.get("r50_deg", 0.09978844939365641))
    r90 = float(summary.get("r90_deg", 0.17431736079690835))

    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.scatter(sky["x_deg"], sky["y_deg"], s=4, alpha=0.55, linewidths=0, label="Gaia-selected members")
    for radius, label, ls in [(r50, r"$R_{50}$", "-"), (r90, r"$R_{90}$", "--")]:
        circ = patches.Circle((0, 0), radius, fill=False, linestyle=ls, linewidth=1.3, edgecolor="black")
        ax.add_patch(circ)
        ax.text(radius / np.sqrt(2), radius / np.sqrt(2), label, fontsize=9, ha="left", va="bottom")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set_aspect("equal", adjustable="box")
    lim = max(np.nanmax(np.abs(sky["x_deg"])), np.nanmax(np.abs(sky["y_deg"])), r90) * 1.07
    ax.set_xlim(lim, -lim)  # astronomical convention: east to the left
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"$\Delta\alpha\cos\delta$ (deg)")
    ax.set_ylabel(r"$\Delta\delta$ (deg)")
    ax.set_title("Gaia DR3 anchored member distribution")
    ax.legend(loc="upper right", frameon=False)
    save_figure(fig, fig_dir / "gaia_members_sky", also_pdf=True, also_png=True)

    # Gaia CMD
    parent = read_csv(parent_path)
    parent = finite(parent, ["bp_rp", "phot_g_mean_mag"])
    mem_cmd = finite(members, ["bp_rp", "phot_g_mean_mag"])
    if len(parent) > max_parent_cmd:
        parent = parent.sample(max_parent_cmd, random_state=42)

    fig, ax = plt.subplots(figsize=(6.2, 6.8))
    ax.scatter(parent["bp_rp"], parent["phot_g_mean_mag"], s=2, alpha=0.08, linewidths=0,
               label="Parent Gaia field")
    ax.scatter(mem_cmd["bp_rp"], mem_cmd["phot_g_mean_mag"], s=5, alpha=0.65, linewidths=0,
               label="Selected members")
    ax.invert_yaxis()
    ax.set_xlabel(r"$G_{\rm BP}-G_{\rm RP}$ (mag)")
    ax.set_ylabel(r"$G$ (mag)")
    ax.set_xlim(np.nanpercentile(parent["bp_rp"], 0.5), np.nanpercentile(parent["bp_rp"], 99.5))
    ax.set_ylim(np.nanpercentile(parent["phot_g_mean_mag"], 99.5), np.nanpercentile(parent["phot_g_mean_mag"], 0.5))
    ax.set_title("Gaia colour--magnitude diagram")
    ax.legend(loc="upper right", frameon=False, markerscale=2.5)
    save_figure(fig, fig_dir / "gaia_cmd", also_pdf=True, also_png=True)


# -----------------------------
# Figure 3: threshold stability
# -----------------------------


def angle_to_signed_around_zero(deg: pd.Series) -> pd.Series:
    """Map angles in degrees to [-90, +90] around 0/180 for compact PA stability view."""
    arr = pd.to_numeric(deg, errors="coerce").to_numpy(dtype=float)
    # circular deviation from 0 deg in [-180, 180]
    signed = ((arr + 180.0) % 360.0) - 180.0
    signed = np.where(signed > 90.0, signed - 180.0, signed)
    signed = np.where(signed < -90.0, signed + 180.0, signed)
    return pd.Series(signed, index=deg.index)


def figure_threshold_stability(package_dir: Path, fig_dir: Path) -> None:
    df = read_csv(package_dir / "results/outer_structure/threshold_stability_matrix.csv")
    df = df[df["field_kind"].astype(str).str.lower().eq("target")].copy()
    df = finite(df, ["rayleigh_R1", "axial_R2", "rayleigh_pa1_deg", "axial_pa2_deg", "n_outer"])
    df = df.sort_values(["quality_mode", "pm_sigma_masyr", "parallax_sigma_mas", "p_threshold", "outer_quantile"]).reset_index(drop=True)
    df["config_index"] = np.arange(1, len(df) + 1)
    df["PA1_signed"] = angle_to_signed_around_zero(df["rayleigh_pa1_deg"])
    df["PA2_signed"] = angle_to_signed_around_zero(df["axial_pa2_deg"])

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), sharex=True)
    ax = axes[0, 0]
    ax.plot(df["config_index"], df["rayleigh_R1"], marker="o", markersize=2.2, linewidth=0.8, label=r"$R_1$")
    ax.plot(df["config_index"], df["axial_R2"], marker="s", markersize=2.0, linewidth=0.8, label=r"$R_2$")
    ax.set_ylabel("Angular statistic")
    ax.set_title("Amplitude stability")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.scatter(df["config_index"], df["n_outer"], s=10, alpha=0.7)
    ax.set_ylabel(r"$N_{\rm outer}$")
    ax.set_title("Outer-sample size")

    ax = axes[1, 0]
    ax.scatter(df["config_index"], df["PA1_signed"], s=10, alpha=0.7, label=r"PA$_1$")
    ax.axhline(0, color="0.4", lw=0.8, linestyle="--")
    ax.set_ylabel("Signed PA from 0 deg")
    ax.set_xlabel("Threshold-grid configuration")
    ax.set_title(r"$m=1$ direction stability")

    ax = axes[1, 1]
    ax.scatter(df["config_index"], df["PA2_signed"], s=10, alpha=0.7, label=r"PA$_2$")
    ax.axhline(0, color="0.4", lw=0.8, linestyle="--")
    ax.set_ylabel("Signed axial PA from 0 deg")
    ax.set_xlabel("Threshold-grid configuration")
    ax.set_title(r"$m=2$ axial-angle stability")

    for ax in axes.flat:
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.grid(True, alpha=0.18, linewidth=0.6)

    fig.suptitle("BH 140 outer-structure threshold stability", y=0.995)
    fig.tight_layout()
    save_figure(fig, fig_dir / "threshold_stability_r1_r2", also_pdf=True, also_png=True)


# -----------------------------
# Figure 4: bootstrap controls
# -----------------------------


def freedman_diaconis_bins(x: np.ndarray, min_bins: int = 30, max_bins: int = 90) -> int:
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return min_bins
    q25, q75 = np.percentile(x, [25, 75])
    iqr = q75 - q25
    if iqr <= 0:
        return min_bins
    bw = 2 * iqr / (len(x) ** (1 / 3))
    if bw <= 0:
        return min_bins
    bins = int(np.ceil((x.max() - x.min()) / bw))
    return int(np.clip(bins, min_bins, max_bins))


def make_bootstrap_hist(x: np.ndarray, target: float, xlabel: str, title: str, out_base: Path,
                        fp_rate: Optional[float] = None) -> None:
    x = x[np.isfinite(x)]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    bins = freedman_diaconis_bins(x)
    ax.hist(x, bins=bins, alpha=0.85, edgecolor="none", label="Matched-control bootstrap")
    ax.axvline(target, color="black", linestyle="--", linewidth=1.8, label="BH 140 target")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Bootstrap count")
    ax.set_title(title)
    if fp_rate is not None:
        ax.text(0.98, 0.95, rf"$f_{{\rm FP}}={fp_rate:.2e}$", transform=ax.transAxes,
                ha="right", va="top", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, axis="y", alpha=0.18, linewidth=0.6)
    save_figure(fig, out_base, also_pdf=True, also_png=True)


def figure_bootstrap_controls(package_dir: Path, fig_dir: Path) -> None:
    dist = read_csv(package_dir / "results/outer_structure/bootstrap_control_distribution.csv.gz")
    summ = read_csv(package_dir / "results/outer_structure/bootstrap_control_summary.csv").iloc[0]
    make_bootstrap_hist(
        pd.to_numeric(dist["R1"], errors="coerce").to_numpy(dtype=float),
        float(summ["target_R1"]),
        r"Rayleigh $R_1$",
        "BH 140 target vs matched-control bootstrap: Rayleigh R1",
        fig_dir / "bootstrap_control_rayleigh_R1",
        float(summ["bootstrap_fp_R1"]),
    )
    make_bootstrap_hist(
        pd.to_numeric(dist["R2"], errors="coerce").to_numpy(dtype=float),
        float(summ["target_R2"]),
        r"Axial $R_2$",
        "BH 140 target vs matched-control bootstrap: axial R2",
        fig_dir / "bootstrap_control_axial_R2",
        float(summ["bootstrap_fp_R2"]),
    )


# -----------------------------
# Figure 5: HST mass function diagnostic
# -----------------------------


def figure_hst_mass_function(package_dir: Path, fig_dir: Path) -> None:
    hst = read_csv(package_dir / "results/hst_mass_function/hst_crossmatch_with_mass.csv")
    bins = read_csv(package_dir / "results/hst_mass_function/hst_mass_function_bins.csv")
    summ = read_csv(package_dir / "results/hst_mass_function/hst_mass_function_summary.csv").iloc[0]
    iso = read_csv(package_dir / "data/external_derived/isochrone_bh140_mist_v1p2_acswfc_feh_m1p00_logage_10p10.csv")
    comp = read_csv(package_dir / "data/external_derived/mgcs_bh140_f814w_artificial_star_completeness.csv")

    hst["color"] = pd.to_numeric(hst.get("F606W_minus_F814W", np.nan), errors="coerce")
    hst["F606W"] = pd.to_numeric(hst.get("F606W", np.nan), errors="coerce")
    hst["F814W"] = pd.to_numeric(hst.get("F814W", np.nan), errors="coerce")
    hst["mass_iso_msun"] = pd.to_numeric(hst.get("mass_iso_msun", np.nan), errors="coerce")
    hst_valid_cmd = hst[np.isfinite(hst["color"]) & np.isfinite(hst["F606W"])]
    hst_mass = hst_valid_cmd[np.isfinite(hst_valid_cmd["mass_iso_msun"])]

    iso = iso.copy()
    iso["color"] = pd.to_numeric(iso["F606W"], errors="coerce") - pd.to_numeric(iso["F814W"], errors="coerce")
    iso["F606W"] = pd.to_numeric(iso["F606W"], errors="coerce")
    iso = iso[np.isfinite(iso["color"]) & np.isfinite(iso["F606W"])]

    comp = finite(comp, ["mag", "completeness"])
    bins = finite(bins, ["mass_mid", "dndm", "raw_count", "weighted_count"])

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2))

    # Panel A: CMD + isochrone
    ax = axes[0]
    if len(hst_valid_cmd):
        ax.scatter(hst_valid_cmd["color"], hst_valid_cmd["F606W"], s=12, alpha=0.45,
                   linewidths=0, label="Gaia--MGCS matched sources")
    if len(hst_mass):
        ax.scatter(hst_mass["color"], hst_mass["F606W"], s=18, alpha=0.8,
                   facecolors="none", edgecolors="black", linewidths=0.7, label="Valid mass assignment")
    if len(iso):
        iso_plot = iso.sort_values("F606W")
        ax.plot(iso_plot["color"], iso_plot["F606W"], color="black", linewidth=1.2, label="MIST ACS/WFC locus")
    ax.invert_yaxis()
    ax.set_xlabel(r"F606W$-$F814W (mag)")
    ax.set_ylabel("F606W (mag)")
    ax.set_title("HST/MGCS CMD and baseline isochrone")
    ax.legend(frameon=False, loc="best")

    # Panel B: completeness curve
    ax = axes[1]
    ax.plot(comp["mag"], comp["completeness"], marker="o", markersize=3, linewidth=1.0)
    ax.set_xlabel("F814W input magnitude")
    ax.set_ylabel("Artificial-star completeness")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("MGCS F814W artificial-star completeness")
    ax.grid(True, alpha=0.18, linewidth=0.6)
    ax.axhline(0.5, color="0.4", linestyle="--", linewidth=0.8)
    ax.text(0.98, 0.08, "50% completeness", transform=ax.transAxes, ha="right", va="bottom", fontsize=8)

    # Panel C: mass-function bins
    ax = axes[2]
    inner = bins[bins["radial_bin"].astype(str).str.lower().eq("inner")].copy()
    if len(inner):
        y = pd.to_numeric(inner["dndm"], errors="coerce")
        x = pd.to_numeric(inner["mass_mid"], errors="coerce")
        raw = pd.to_numeric(inner["raw_count"], errors="coerce")
        yerr = np.where(raw > 0, y / np.sqrt(raw), np.nan)
        ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=2.5, linewidth=0.9, markersize=4,
                    label="Central HST sample")
        fit_ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        alpha_inner = pd.to_numeric(pd.Series([summ.get("alpha_inner")]), errors="coerce").iloc[0]
        if fit_ok.sum() >= 2 and np.isfinite(alpha_inner):
            # Normalize model to median of available bins for visual guide.
            x_model = np.linspace(np.nanmin(x[fit_ok]), np.nanmax(x[fit_ok]), 200)
            norm_x = np.nanmedian(x[fit_ok])
            norm_y = np.nanmedian(y[fit_ok])
            y_model = norm_y * (x_model / norm_x) ** (-alpha_inner)
            ax.plot(x_model, y_model, color="black", linestyle="--", linewidth=1.0,
                    label=rf"visual fit guide, $\alpha={alpha_inner:.2f}$")
    ax.set_yscale("log")
    ax.set_xlabel(r"Mass ($M_\odot$)")
    ax.set_ylabel(r"Completeness-corrected $dN/dm$")
    ax.set_title("Central mass-function diagnostic")
    ax.legend(frameon=False, loc="best")
    ax.grid(True, which="both", alpha=0.18, linewidth=0.6)
    valid_n = int(pd.to_numeric(pd.Series([summ.get("valid_mass_n")]), errors="coerce").fillna(0).iloc[0])
    outer_n = int(pd.to_numeric(pd.Series([summ.get("outer_n")]), errors="coerce").fillna(0).iloc[0])
    ax.text(0.98, 0.95, f"valid mass N = {valid_n}\nouter HST bin N = {outer_n}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)

    fig.suptitle("HST/MGCS completeness-corrected central mass-function diagnostic", y=1.02)
    fig.tight_layout()
    save_figure(fig, fig_dir / "hst_mass_function_diagnostic", also_pdf=True, also_png=True)


# -----------------------------
# Driver
# -----------------------------


def generate_all(package_dir: Path, fig_dir: Optional[Path] = None, max_parent_cmd: int = 80000) -> None:
    package_dir = package_dir.resolve()
    if fig_dir is None:
        fig_dir = package_dir / "figures"
    else:
        fig_dir = fig_dir.resolve()
    ensure_dir(fig_dir)

    print(f"Package directory: {package_dir}")
    print(f"Output figures:    {fig_dir}")

    tasks = [
        ("workflow", lambda: figure_workflow(package_dir, fig_dir)),
        ("Gaia membership sky/CMD", lambda: figure_gaia_membership(package_dir, fig_dir, max_parent_cmd=max_parent_cmd)),
        ("threshold stability", lambda: figure_threshold_stability(package_dir, fig_dir)),
        ("bootstrap controls", lambda: figure_bootstrap_controls(package_dir, fig_dir)),
        ("HST mass-function diagnostic", lambda: figure_hst_mass_function(package_dir, fig_dir)),
    ]

    for name, task in tasks:
        print(f"Generating: {name}")
        task()

    print("Done. Generated figure files:")
    for p in sorted(fig_dir.glob("*")):
        if p.suffix.lower() in {".png", ".pdf"}:
            print("  ", p)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate BH140 manuscript figures from the validation package.")
    parser.add_argument("--package-dir", default=".", help="Path to BH140_multi_survey_validation_v1.0 package root.")
    parser.add_argument("--fig-dir", default=None, help="Output figure directory. Default: <package-dir>/figures")
    parser.add_argument("--max-parent-cmd", type=int, default=80000, help="Maximum number of parent Gaia sources plotted in CMD.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    package_dir = Path(args.package_dir)
    fig_dir = Path(args.fig_dir) if args.fig_dir else None
    generate_all(package_dir, fig_dir=fig_dir, max_parent_cmd=args.max_parent_cmd)


if __name__ == "__main__":
    main()
