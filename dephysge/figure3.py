"""Figure 3 from recomputed manuscript statistics."""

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
        "legend.fontsize": 8.0,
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


MODEL_ORDER = [
    "GBLUP",
    "GBLUP-G×E",
    "RKHS-G×E",
    "BayesB",
    "CatBoost",
    "LightGBM",
    "TabM",
    "mm + ZSEMF",
    "MegaSEM",
    "DePhysGE",
]


def main(data_dir, out_dir):
    from pathlib import Path

    TASK_ROOT = Path(__file__).resolve().parents[1]
    if TASK_ROOT not in Path(out_dir).resolve().parents:
        raise ValueError(out_dir)

    df_lb = pd.read_csv(
        os.path.join(data_dir, "table1_leaderboard.csv"), encoding="utf-8-sig"
    )
    df_lb = df_lb.set_index("model").loc[MODEL_ORDER].reset_index()
    t1_ci = pd.read_csv(
        os.path.join(data_dir, "table1_paired_ci.csv"), encoding="utf-8-sig"
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.8, 5.8),
        gridspec_kw={"width_ratios": [1.16, 1.0], "wspace": 0.36},
    )

    # Panel A: Annotated Performance Heatmap across 5 Regimes
    dims_cols = ["G+E+_r", "G-E+_r", "2018-2024_G+E-_r", "2018-2024_G-E-_r", "2025_r"]
    dims_labels = [
        "G+E+\n(Known-Env)",
        "G−E+\n(Unseen G)",
        "G+E−\n(Future E)",
        "G−E−\n(Unseen G&E)",
        "2025\nTest",
    ]
    mat = df_lb[dims_cols].values.astype(float)

    # Use 2nd-lowest value as lower anchor so extreme outlier (mm+ZSEMF) does not wash out top-model contrast
    col_low = np.partition(mat, 1, axis=0)[1:2, :]
    col_max = mat.max(axis=0, keepdims=True)
    mat_norm = np.clip(
        (mat - col_low) / np.maximum(col_max - col_low, 1e-9), -0.08, 1.0
    )

    im = ax1.imshow(mat_norm, cmap="YlGnBu", aspect="auto", vmin=-0.10, vmax=1.08)
    ax1.set_xticks(range(len(dims_cols)))
    ax1.set_xticklabels(dims_labels, fontsize=8.4, fontweight="bold")
    ax1.set_yticks(range(len(df_lb)))
    ax1.set_yticklabels(df_lb["model"].tolist(), fontsize=8.8)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.get_yticklabels()[-1].set_color(NAVY)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            norm_v = mat_norm[i, j]
            is_best = np.isclose(val, col_max[0, j], atol=1e-6)
            txt = f"{val:.4f}*" if is_best else f"{val:.4f}"
            ax1.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8.2 if is_best else 8.0,
                fontweight="bold" if (is_best or i == mat.shape[0] - 1) else "normal",
                color="white" if norm_v >= 0.62 else "#111111",
            )

    rect = patches.Rectangle(
        (-0.49, mat.shape[0] - 1.49),
        mat.shape[1] - 0.02,
        0.98,
        fill=False,
        edgecolor=AMBER,
        linewidth=2.0,
        zorder=5,
    )
    ax1.add_patch(rect)
    ax1.set_xticks(np.arange(-0.5, len(dims_cols), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(df_lb), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax1.tick_params(which="minor", bottom=False, left=False)
    for sp in ax1.spines.values():
        sp.set_visible(False)

    cbar = plt.colorbar(im, ax=ax1, fraction=0.040, pad=0.03, aspect=26)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low", "Mid", "Best"])
    cbar.set_label("Column-Scaled Performance", fontsize=8.3)
    cbar.ax.tick_params(labelsize=7.8)
    ax1.set_title("Within-Env Pearson r Across Validation Regimes", pad=10)
    panel_label(ax1, "A", x=-0.24, y=1.07)

    # Panel B: Paired Bootstrap 95% CI Forest Plot (DePhysGE - External Baseline)
    baselines = [
        ("BayesB", "vs. BayesB"),
        ("MegaSEM", "vs. MegaSEM"),
        ("GBLUP", "vs. GBLUP"),
        ("GBLUP-G×E", "vs. GBLUP-G×E"),
        ("TabM", "vs. TabM"),
        ("CatBoost", "vs. CatBoost"),
        ("LightGBM", "vs. LightGBM"),
        ("RKHS-G×E", "vs. RKHS-G×E"),
    ]
    series_specs = [
        ("G−E− (131 envs)", "2018-2024", "cv1", CORAL, "o", +0.23),
        ("7-Yr Rolling (189 envs)", "2018-2024", "r", NAVY, "s", 0.0),
        ("2025 Test (24 envs)", "2025", "r", AMBER, "D", -0.23),
    ]
    y_pos = np.arange(len(baselines))[::-1]
    ax2.axvline(0, color="#334155", lw=1.0, ls="--", zorder=1)

    for s_label, per, met, col_hex, mk, dy in series_specs:
        first_plotted = False
        for idx_b, (b_id, _) in enumerate(baselines):
            sub = t1_ci[
                (t1_ci["period"].astype(str) == per)
                & (t1_ci["metric"] == met)
                & (t1_ci["right"] == b_id)
            ]
            if sub.empty:
                continue
            row = sub.iloc[0]
            delta, lo, hi = float(row["delta"]), float(row["lo95"]), float(row["hi95"])
            sig = (lo > 0 and hi > 0) or (lo < 0 and hi < 0)
            yy = y_pos[idx_b] + dy
            ax2.errorbar(
                delta,
                yy,
                xerr=[[delta - lo], [hi - delta]],
                fmt=mk,
                color=col_hex,
                mfc=col_hex if sig else "white",
                mec=col_hex,
                ms=5.2,
                elinewidth=1.35,
                capsize=2.5,
                label=s_label if not first_plotted else None,
                zorder=4,
            )
            first_plotted = True

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([b[1] for b in baselines], fontsize=8.5)
    ax2.set_xlabel("Paired Δ Within-Env Pearson r (DePhysGE − Baseline)")
    ax2.set_xlim(-0.010, 0.145)
    ax2.grid(axis="x", zorder=0)
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#E2E8F0",
        fontsize=7.6,
    )
    contrasts = t1_ci[t1_ci.right.eq("mm + ZSEMF") & t1_ci.metric.eq("r")].set_index(
        "period"
    )
    seven = contrasts.loc["2018-2024", "delta"]
    last = contrasts.loc["2025", "delta"]
    sig_note = (
        "All 95% CIs exclude 0 (filled)"
        if ((t1_ci.lo95 > 0) | (t1_ci.hi95 < 0)).all()
        else "Filled symbols exclude 0"
    )
    ax2.text(
        0.98,
        0.24,
        f"{sig_note}\nOff-scale vs. mm+ZSEMF:\n{seven:+.3f} (7-Yr), {last:+.3f} (2025)",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
    )
    ax2.set_title("Paired Bootstrap 95% CIs (5,000 Resamples)", pad=10)
    panel_label(ax2, "B", x=-0.20, y=1.07)

    save_pub_figure(fig, out_dir, "Fig3_FourDim_Progression_CI")
