"""Figure 4 from recomputed manuscript statistics."""

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

NAVY = "#1B365D"
TEAL = "#2A8C82"
AMBER = "#D9822B"
CORAL = "#C04848"
SLATE = "#5B7FA6"
PURPLE = "#6C5B7B"
GRAY = "#94A3B8"


def save_pub_figure(fig, out_dir: str, stem: str, dpi_tif: int = 600):
    os.makedirs(out_dir, exist_ok=True)
    tif_path = os.path.join(out_dir, f"{stem}.tif")
    tmp_png = os.path.join(out_dir, f"._tmp_{stem}_600.png")
    fig.savefig(tmp_png, dpi=dpi_tif, bbox_inches="tight", facecolor="white")
    with Image.open(tmp_png) as im:
        im.convert("RGB").save(tif_path, compression="tiff_lzw", dpi=(dpi_tif, dpi_tif))
    os.remove(tmp_png)
    plt.close(fig)
    print(os.path.basename(tif_path))


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.09):
    ax.text(
        x,
        y,
        letter.upper(),
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        va="top",
        ha="left",
        color="#111111",
    )


def main(data_dir, out_dir):
    from pathlib import Path

    TASK_ROOT = Path(__file__).resolve().parents[1]
    if TASK_ROOT not in Path(out_dir).resolve().parents:
        raise ValueError(out_dir)

    df_yr = pd.read_csv(
        os.path.join(data_dir, "annual_2018_2025.csv"), encoding="utf-8-sig"
    )
    df_env = pd.read_csv(
        os.path.join(data_dir, "environment_rolling.csv"), encoding="utf-8-sig"
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.4, 4.8),
        gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.26},
    )

    yrs_eval = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    plot_models = [
        ("DePhysGE", "DePhysGE", NAVY, "o", 2.4, "-"),
        ("RKHS-G×E", "RKHS-G×E", TEAL, "s", 1.8, "--"),
        ("LightGBM", "LightGBM", AMBER, "^", 1.6, "-."),
        ("TabM", "TabM", PURPLE, "P", 1.5, ":"),
        ("GBLUP-G×E", "GBLUP-G×E", SLATE, "D", 1.4, ":"),
        ("GBLUP", "GBLUP", GRAY, "v", 1.35, ":"),
    ]

    for wy in [2018, 2020, 2022, 2024]:
        ax1.axvspan(wy - 0.38, wy + 0.38, color="#FEE2E2", alpha=0.45, zorder=0)
    ax1.axvline(2024.5, color="#334155", ls="--", lw=1.2, zorder=2)
    ax1.text(
        2024.58,
        0.535,
        "2025\nTest",
        fontsize=7.8,
        fontweight="bold",
        color="#92400E",
        va="top",
    )

    for mid, mlab, col, mk, lw, ls in plot_models:
        sub = df_yr[df_yr["model"] == mid].set_index("year")
        vals = [float(sub.loc[y, "r"]) for y in yrs_eval]
        ax1.plot(
            yrs_eval,
            vals,
            marker=mk,
            color=col,
            lw=lw,
            ls=ls,
            ms=5.0,
            label=mlab,
            zorder=5 if mlab == "DePhysGE" else 3,
        )

    ax1.set_xticks(yrs_eval)
    ax1.set_ylabel("Mean Within-Environment Pearson r")
    ax1.set_ylim(0.06, 0.56)
    ax1.grid(axis="y", zorder=0)
    wave_patch = patches.Patch(
        facecolor="#FEE2E2", alpha=0.6, label="New-hybrid wave (G−E−)"
    )
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(
        handles + [wave_patch],
        labels + ["New-hybrid wave (G−E−)"],
        loc="lower right",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.93,
        edgecolor="#E2E8F0",
        fontsize=7.3,
    )
    ax1.set_title("Annual Temporal Generalization vs. External Baselines", pad=10)
    panel_label(ax1, "A")

    # Panel B: DePhysGE Per-Environment Accuracy Distribution (2018-2025, n = 213 envs)
    em_main = df_env[df_env["model"] == "DePhysGE"].copy()
    em_main["year"] = em_main["year"].astype(int)
    data_by_yr = [em_main[em_main["year"] == y]["r"].dropna().values for y in yrs_eval]

    bp = ax2.boxplot(
        data_by_yr,
        positions=yrs_eval,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", lw=1.5),
        whiskerprops=dict(color="#475569", lw=1.0),
        capprops=dict(color="#475569", lw=1.0),
    )
    for patch, y in zip(bp["boxes"], yrs_eval):
        if y == 2025:
            patch.set_facecolor("#FDE68A")
            patch.set_edgecolor(AMBER)
        elif y in (2018, 2020, 2022, 2024):
            patch.set_facecolor("#FECACA")
            patch.set_edgecolor(CORAL)
        else:
            patch.set_facecolor("#DBEAFE")
            patch.set_edgecolor(NAVY)
        patch.set_alpha(0.75)

    rng = np.random.default_rng(42)
    for y, vals in zip(yrs_eval, data_by_yr):
        jitter = rng.normal(0, 0.08, size=len(vals))
        ax2.scatter(
            np.full(len(vals), y) + jitter,
            vals,
            s=11,
            alpha=0.55,
            color="#1E293B",
            zorder=4,
        )

    ax2.axvline(2024.5, color="#334155", ls="--", lw=1.2)
    ax2.axhline(0, color="#94A3B8", ls=":", lw=0.9)
    ax2.set_xticks(yrs_eval)
    ax2.set_ylabel("Environment-Level Pearson r (n = 213 envs)")
    ax2.set_ylim(-0.18, 0.85)
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("DePhysGE Per-Environment Accuracy Distribution", pad=10)
    panel_label(ax2, "B", x=-0.15)

    save_pub_figure(fig, out_dir, "Fig4_Temporal_Env_Distribution")
