"""Figure S2 from recomputed manuscript statistics."""

import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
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
        "legend.fontsize": 7.8,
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
GRAY = "#7F8C8D"


def save_tif_600(fig, out_dir: str, stem: str, dpi_tif: int = 600):
    os.makedirs(out_dir, exist_ok=True)
    tif_path = os.path.join(out_dir, f"{stem}.tif")
    tmp_png = os.path.join(out_dir, f"._tmp_{stem}_600.png")
    fig.savefig(tmp_png, dpi=dpi_tif, bbox_inches="tight", facecolor="white")
    with Image.open(tmp_png) as im:
        im.convert("RGB").save(tif_path, compression="tiff_lzw", dpi=(dpi_tif, dpi_tif))
    os.remove(tmp_png)
    plt.close(fig)
    print(os.path.basename(tif_path))


def panel_label(ax, letter: str, x: float = -0.15, y: float = 1.10):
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


MODEL_ORDER = [
    "mm + ZSEMF",
    "MegaSEM",
    "BayesB",
    "GBLUP",
    "CatBoost",
    "TabM",
    "LightGBM",
    "GBLUP-G×E",
    "RKHS-G×E",
    "DePhysGE",
]


def main(data_dir, out_dir):
    from pathlib import Path

    TASK_ROOT = Path(__file__).resolve().parents[1]
    if TASK_ROOT not in Path(out_dir).resolve().parents:
        raise ValueError(out_dir)

    pa_cal = pd.read_csv(os.path.join(data_dir, "calibration.csv"))
    df_lb = pd.read_csv(
        os.path.join(data_dir, "table1_leaderboard.csv"), encoding="utf-8-sig"
    ).set_index("model")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.4, 5.0),
        gridspec_kw={"width_ratios": [1.02, 1.18], "wspace": 0.34},
    )

    # Panel A: Annual Absolute Yield Calibration Bias (Mg/ha)
    cal_periods = [
        "2018",
        "2019",
        "2020",
        "2021",
        "2022",
        "2023",
        "2024",
        "2018-2024",
        "2025",
    ]
    cal_labels = ["18", "19", "20", "21", "22", "23", "24", "7-Yr", "25"]
    xc = np.arange(len(cal_periods))

    cal_specs = [
        ("Single-Baseline", "Single-Baseline", "#94A3B8", "v", "--"),
        ("OOF-Adaptive", "OOF-Adaptive", AMBER, "s", "-."),
        ("Dual-Baseline", "Dual-Baseline", TEAL, "o", "-"),
    ]
    ax1.axhline(0.0, color="#111111", lw=1.0, ls=":", zorder=1)
    ax1.axvspan(6.5, 7.5, color="#FEF3C7", alpha=0.5, zorder=0)
    ax1.axvline(7.5, color="#334155", ls="--", lw=1.1)

    for mid, mlab, col, mk, ls in cal_specs:
        sub = pa_cal[pa_cal["model"] == mid].set_index("period")
        biases = [float(sub.loc[p, "bias"]) for p in cal_periods]
        ax1.plot(
            xc,
            biases,
            marker=mk,
            ms=5.3,
            lw=2.2 if mid == "Dual-Baseline" else 1.6,
            color=col,
            ls=ls,
            label=mlab,
            zorder=4 if mid == "Dual-Baseline" else 3,
        )

    bias = pa_cal[pa_cal.period.astype(str) == "2025"].set_index("model").bias
    fixed = bias["Dual-Baseline"]
    default = bias["Single-Baseline"]
    ax1.annotate(
        f"2025 Test Bias:\n{fixed:.4f} Mg/ha\n(vs. {default:.4f})".replace("-", "−"),
        xy=(8, fixed),
        xytext=(5.0, 1.02),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
        fontsize=7.6,
        fontweight="bold",
        color="#0F5132",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=TEAL, lw=0.8),
    )

    ax1.set_xticks(xc)
    ax1.set_xticklabels(cal_labels, fontsize=8.3)
    ax1.set_ylabel("Mean Yield Bias (Pred − Obs, Mg/ha)")
    ax1.grid(axis="y", zorder=0)
    ax1.set_ylim(-2.35, 1.48)
    ax1.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#E2E8F0",
        fontsize=7.6,
    )
    ax1.set_title("Absolute Yield Calibration Bias (2018–2025)", pad=10)
    panel_label(ax1, "A", x=-0.16)

    # Panel B compares top-decile selection in known environments.
    y_pos = np.arange(len(MODEL_ORDER))
    t10_pp = [float(df_lb.loc[m, "G+E+_Top10"]) * 100.0 for m in MODEL_ORDER]
    t10_mp = [float(df_lb.loc[m, "G-E+_Top10"]) * 100.0 for m in MODEL_ORDER]

    h = 0.36
    ax2.barh(
        y_pos + h / 2,
        t10_pp,
        height=h,
        color=NAVY,
        alpha=0.88,
        label="G+E+ Top-10% Precision (%)",
        zorder=3,
    )
    ax2.barh(
        y_pos - h / 2,
        t10_mp,
        height=h,
        color=TEAL,
        alpha=0.85,
        label="G−E+ Top-10% Precision (%)",
        zorder=3,
    )

    ax2.text(
        t10_pp[-1] + 0.22,
        y_pos[-1] + h / 2,
        f"{t10_pp[-1]:.2f}%*",
        va="center",
        ha="left",
        fontsize=7.8,
        fontweight="bold",
        color=NAVY,
    )
    ax2.text(
        t10_mp[-1] + 0.22,
        y_pos[-1] - h / 2,
        f"{t10_mp[-1]:.2f}%*",
        va="center",
        ha="left",
        fontsize=7.8,
        fontweight="bold",
        color=TEAL,
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(MODEL_ORDER, fontsize=8.6)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.get_yticklabels()[-1].set_color(NAVY)
    ax2.set_xlabel("Top-10% High-Yield Hybrid Selection Precision (%)")
    ax2.set_xlim(17.0, 28.6)
    ax2.grid(axis="x", zorder=0)
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#E2E8F0",
        fontsize=7.6,
    )
    ax2.set_title(
        "Known-Env Top-10% Precision (9 External Baselines vs. DePhysGE)", pad=10
    )
    panel_label(ax2, "B", x=-0.20)

    save_tif_600(fig, out_dir, "FigS2_Calibration_Bias_KnownEnv_Metrics")
