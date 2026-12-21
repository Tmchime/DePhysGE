import sys
from pathlib import Path

import numpy as np
import pandas as pd

TASK_ROOT = Path(__file__).resolve().parents[1]


def safe(p):
    if TASK_ROOT not in p.resolve().parents:
        raise ValueError(p)
    return p.resolve()


def tab(n, folder=None):
    return pd.read_csv((folder or PA) / (n + ".csv"))


SUP = None
import matplotlib as mpl
from PIL import Image

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches as mp
from matplotlib import patheffects as effects
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

MODEL = "DePhysGE"
N = "#1B365D"
T = "#21847C"
A = "#D9822B"
C = "#BA454B"
B = "#557DA6"
P = "#735B82"
G = "#8798AB"
K = "#172B41"
S = "#43566B"
L = "#DDE5ED"
Y = "#FFF3CF"
R = "#FBE5E5"
H = "#EEF4FA"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5,
        "text.color": K,
        "axes.labelcolor": K,
        "axes.linewidth": 0.6,
        "axes.edgecolor": S,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 7.6,
        "axes.labelpad": 2.8,
        "axes.axisbelow": True,
        "xtick.color": S,
        "ytick.color": S,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "grid.color": L,
        "grid.linewidth": 0.48,
        "legend.frameon": False,
        "legend.fontsize": 6.9,
        "legend.handlelength": 1.45,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.1,
        "legend.borderaxespad": 0,
        "legend.borderpad": 0,
        "lines.solid_capstyle": "round",
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
    }
)
stems = [
    "",
    "Fig1_G2F_Dataset_Manifold",
    "Fig2_Architecture_Validation",
    "Fig3_FourDim_Progression_CI",
    "Fig4_Temporal_Env_Distribution",
    "Fig5_Mechanism_Ablations",
    "Fig6_Weights_Calibration",
]
heights = [0, 128, 80, 80, 70, 126, 69]


def page(i):
    global fig, h
    h = heights[i]
    fig = plt.figure(
        figsize=(round(178 / 25.4 * 600) / 600, round(h / 25.4 * 600) / 600),
        dpi=150,
        facecolor="white",
    )


def axes(x, y, w, t):
    return fig.add_axes([x / 178, 1 - (y + t) / h, w / 178, t / h])


def note(x, y, s, fs=7, c=S, b=False, ha="left", **kw):
    return fig.text(
        x / 178,
        1 - y / h,
        s,
        ha=ha,
        va="center",
        fontsize=fs,
        color=c,
        weight="bold" if b else "normal",
        **kw,
    )


def title(x, y, ch, lab):
    note(x, y, ch, 10.2, N, True)
    note(x + 6, y, lab, 8.65, K, True)


def key(x, y, handles, cols, **kwargs):
    fig.legend(
        handles=handles,
        bbox_to_anchor=(x / 178, 1 - y / h),
        loc="center",
        ncol=cols,
        **kwargs,
    )


def line(c, l, m="o", ls="-", **kw):
    return Line2D([], [], marker=m, color=c, label=l, ls=ls, **kw)


def patch(c, l):
    return mp.Patch(color=c, label=l, lw=0)


def out(i):
    fig.canvas.draw()
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text() and not t.get_clip_on():
            box = t.get_window_extent(fig.canvas.get_renderer())
            if (
                box.x0 < 0
                or box.x1 > fig.bbox.width
                or box.y0 < 0
                or box.y1 > fig.bbox.height
            ):
                print("Check bounds", i, t.get_text(), file=sys.stderr)
    f = safe(OUT / (stems[i] + ".tif"))
    assert f.parent == OUT and not f.exists()
    fig.set_dpi(600)
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    assert im.size == (round(178 * 600 / 25.4), round(h * 600 / 25.4)), im.size
    with f.open("xb") as fp:
        im.save(fp, format="TIFF", compression="tiff_lzw", dpi=(600, 600))
    print(f.name)
    plt.close(fig)


def year12(ax, yrs):
    ax.set_xlim(2013.47, 2025.53)
    ax.set_xticks(
        yrs, yrs, rotation=50, ha="right", rotation_mode="anchor", fontsize=6.65
    )
    ax.grid(axis="y")


def fig1():
    page(1)
    u, e, g = [
        tab(x, SUP)
        for x in ("g2f_yearly_profile", "g2f_env_manifold_2d", "g2f_geno_manifold_2d")
    ]
    assert (len(u), len(e), len(g)) == (12, 321, 5901)
    yr = u.year.values
    title(2, 4, "A", "Trial size and hybrid turnover")
    a = axes(13, 15, 64, 39)
    year12(a, yr)
    bars = a.bar(
        yr,
        u.n_keys / 1000,
        width=0.65,
        color="#C8D5E4",
        linewidth=0.4,
        edgecolor="#93A9C1",
    )
    bars[-1].set_facecolor("#F6D58B")
    bars[-1].set_edgecolor(A)
    a.set_ylabel("Environment × hybrid keys (10³)")
    a.set_ylim(0, 20)
    a.set_yticks(range(0, 21, 5))
    r = a.twinx()
    r.spines["right"].set_visible(True)
    r.set_ylim(-4, 108)
    r.set_yticks(range(0, 101, 25))
    r.set_ylabel("Previously observed (%)", color=N)
    r.plot(yr[1:], u.pct_seen_location[1:], "s--", color=T, ms=3.3, lw=1.1)
    r.plot(yr[1:], u.pct_seen_hybrid[1:], "o-", color=N, ms=3.8, lw=1.45)
    for y in [2018, 2020, 2022, 2024]:
        val = u.loc[u.year == y, "pct_seen_hybrid"].item()
        r.annotate(
            f"{val:.1f}%",
            (y, val),
            xytext=(0, 6),
            textcoords="offset points",
            color="#9D2834",
            weight="bold",
            fontsize=6.4,
            ha="center",
            path_effects=[effects.withStroke(linewidth=1.3, foreground="white")],
        )
    key(
        45,
        10,
        [
            patch("#C8D5E4", "Keys"),
            patch("#F6D58B", "2025"),
            line(N, "Seen hybrid"),
            line(T, "Seen location", "s", "--"),
        ],
        4,
        columnspacing=0.85,
        fontsize=6.65,
    )
    title(94, 4, "B", "Environmental variation")
    a = axes(106, 15, 55, 39)
    a.grid(True)
    norm = Normalize(e.lat.min(), e.lat.max())
    ps = []
    for blind, m, s, ec, lab in [
        (False, "o", 17, "white", "2014–2024"),
        (True, "D", 23, K, "2025"),
    ]:
        z = e[(e.year == 2025) == blind]
        sc = a.scatter(
            z.pc1,
            z.pc2,
            c=z.lat,
            cmap="viridis",
            norm=norm,
            s=s,
            marker=m,
            edgecolor=ec,
            lw=0.65 if blind else 0.27,
            zorder=4,
        )
        ps.append(line("#72969F", f"{lab} (n = {len(z)})", m, "none", mec=ec, mew=0.6))
    key(135, 10, ps, 2)
    cb = fig.colorbar(sc, cax=axes(163, 15, 2.1, 39))
    cb.set_label("Latitude (°N)")
    cb.ax.tick_params(labelsize=6.5)

    def pc(a, d, prec):
        a.set_xlabel(f"PC1 ({d.pc1_var_ratio.iloc[0] * 100:.{prec}f}%)")
        a.set_ylabel(f"PC2 ({d.pc2_var_ratio.iloc[0] * 100:.{prec}f}%)")

    pc(a, e, 1)
    title(2, 68, "C", "Genomic variation across 5,901 hybrids")
    a = axes(13, 79, 64, 38)
    a.grid(True)
    ps = []
    for sel, c, s, al, l in [
        ((g.first_year <= 2017) & (g.in_2025 == 0), "#879BB4", 5, 0.42, "2014–17"),
        ((g.first_year >= 2018) & (g.in_2025 == 0), B, 5, 0.46, "2018–24"),
        (g.in_2025 == 1, C, 8, 0.8, "2025"),
    ]:
        z = g[sel]
        a.scatter(
            z.pc1,
            z.pc2,
            s=s,
            c=c,
            alpha=al,
            edgecolors="white" if c == C else "none",
            linewidths=0.2,
        )
        ps.append(line(c, f"{l} ({len(z):,})", "o", "none"))
    key(44, 74, ps, 3, columnspacing=0.55, handlelength=0.85, fontsize=6.5)
    pc(a, g, 2)
    title(94, 68, "D", "Missing high-density genotypes")
    a = axes(106, 79, 69, 38)
    year12(a, yr)
    v = u.hd_missing_pct
    a.bar(
        yr,
        v,
        width=0.67,
        color=[C if x >= 3 else A if x >= 2 else B for x in v],
        zorder=3,
    )
    a.set_ylim(0, 5)
    a.set_ylabel("Keys without HD genotype (%)")
    for x, y, k in zip(yr, v, u.hd_missing_keys):
        if y >= 2:
            a.text(
                x,
                y + 0.12,
                f"{y:.2f}%\n({int(k)})",
                ha="center",
                va="bottom",
                fontsize=6.25,
                weight="bold",
            )
    a.axhline(v.mean(), ls="--", lw=0.9, color=S)
    key(
        139,
        74,
        [
            line(S, f"Mean ({v.mean():.2f}%)", "", "--"),
            patch(B, "<2%"),
            patch(A, "2–<3%"),
            patch(C, "≥3%"),
        ],
        4,
        fontsize=6.6,
        columnspacing=0.85,
    )
    out(1)


def fig2():
    page(2)
    title(2, 4, "A", "DePhysGE architecture")
    title(103, 4, "B", "Four validation settings")
    ax = axes(0, 0, 178, 80)
    ax.set(xlim=(0, 178), ylim=(80, 0))
    ax.axis("off")

    def box(x, y, w, t, lab, sub, edge=N, face=H, fs=7.6, ss=6.8):
        ax.add_patch(
            mp.FancyBboxPatch(
                (x, y),
                w,
                t,
                boxstyle="round,pad=0,rounding_size=1.45",
                fc=face,
                ec=edge,
                lw=0.8,
                zorder=3,
            )
        )
        note(x + w / 2, y + t * (0.29 if sub else 0.5), lab, fs, edge, True, "center")
        if sub:
            note(
                x + w / 2, y + t * 0.685, sub, ss, K, False, "center", linespacing=1.08
            )

    def arrow(x, y, y1, col=S):
        ax.add_patch(
            mp.FancyArrowPatch(
                (x, y),
                (x, y1),
                arrowstyle="-|>",
                lw=0.78,
                color=col,
                mutation_scale=7,
                shrinkA=0.1,
                shrinkB=0.25,
            )
        )

    box(
        2.5,
        9,
        47,
        11,
        "Genomic and pedigree inputs",
        "High-density SNPs and parent IDs",
    )
    box(
        52.5,
        9,
        47,
        11,
        "Environmental inputs",
        "Daily weather, soil and management",
        T,
        "#ECF8F4",
    )
    ax.plot([26, 26, 76, 76], [20, 23, 23, 20], lw=0.8, c=S)
    ax.plot([13.875, 88.125], [23, 23], lw=0.8, c=S)
    branches = [
        ("MK-GE", "Multi-kernel\nG × E model", N, "#E6F1FA"),
        ("SymAMMI", "Symmetric\nbilinear G × E", B, "#EEF4FA"),
        ("DePhys-ODE", "Linear main effect\nand physical ODE", "#A85A13", "#FFF5DE"),
        ("DualRAG", "Dual-space\nretrieval", P, "#F5EFF8"),
    ]
    for j, (name, sub, c, f) in enumerate(branches):
        x = 2.5 + j * 24.75
        box(x, 27, 22.75, 14, name, sub, c, f, 7.3, 6.5)
        arrow(x + 11.375, 23, 27)
        arrow(x + 11.375, 41, 45, c)
    box(
        2.5,
        45,
        97,
        6.5,
        "Parent-based score alignment once per branch after seed averaging",
        "",
        S,
        "#F4F7F9",
        7.25,
    )
    arrow(51, 51.5, 55, N)
    box(
        2.5,
        55,
        97,
        9.5,
        "Historical shrinkage fusion",
        "Prior weights and past out-of-fold predictions yield within-environment ranks",
    )
    arrow(51, 64.5, 68, C)
    box(
        2.5,
        68,
        97,
        9.5,
        "Absolute yield calibration",
        "Long-term trend and recent mean combined with historical scaling",
        "#A2383C",
        "#FEF1EF",
    )
    note(130, 13, "Known (E+)", 7.5, T, True, "center")
    note(161, 13, "Future (E−)", 7.5, N, True, "center")
    for y, s in [(27, "Seen\nhybrid\n(G+)"), (48, "Unseen\nhybrid\n(G−)")]:
        note(108.5, y, s, 7, K, True, "center")
    for x, y, lab, sub, c, f in [
        (115.5, 18, "G+E+", "Within-environment\nrandom folds", T, "#EAF7F2"),
        (146.5, 18, "G+E−", "Rolling validation\nof seen hybrids", N, H),
        (115.5, 39, "G−E+", "Folds grouped\nby hybrid", T, "#EAF7F2"),
        (146.5, 39, "G−E−", "Rolling validation\nof unseen hybrids", C, "#FEF1EF"),
    ]:
        box(x, y, 29, 18, lab, sub, c, f, 9.0, 6.95)
    note(130, 60.5, "Fixed weights", 6.8, T, True, "center")
    note(161, 60.5, "Rolling weights", 6.8, N, True, "center")
    box(
        103.5,
        64.5,
        72,
        13,
        "2025 independent test",
        "Models trained through 2024\n2025 yields held out for evaluation",
        "#99530D",
        "#FFF6DA",
        8,
        6.9,
    )
    out(2)


yrs = np.arange(2018, 2026)
period = [str(x) for x in yrs[:-1]] + ["2018-2024", "2025"]
short = ["’18", "’19", "’20", "’21", "’22", "’23", "’24", "7 yr", "’25"]


def fig5():
    page(5)
    title(2, 4, "A", "Change in branch correlations")
    title(94, 4, "B", "Weather permutation test")
    title(2, 67, "C", "Ablation in rolling validation")
    title(94, 67, "D", "Ablation in the 2025 test set")
    a = axes(18.5, 15, 57, 37)
    m = tab("correlation_change").to_numpy()
    assert np.allclose(m, m.T) and np.isfinite(m).all()
    im = a.imshow(
        m, cmap="RdBu_r", aspect="auto", vmin=-0.06, vmax=0.06, interpolation="nearest"
    )
    labs = ["MK-GE", "SymAMMI", "DePhys-ODE", "DualRAG"]
    a.set_xticks(range(4), labs, fontsize=6.7)
    a.set_yticks(range(4), labs, fontsize=6.85)
    for i, j in np.ndindex(m.shape):
        v = m[i, j]
        a.text(
            j,
            i,
            f"{v:+.4f}".replace("-", "−") if abs(v) > 1e-6 else "0.0000",
            va="center",
            ha="center",
            fontsize=7.1,
            weight="bold" if abs(v) > 0.03 else "normal",
            color="white" if abs(v) > 0.036 else S,
        )
    a.spines[:].set_visible(False)
    for k in [0.5, 1.5, 2.5]:
        a.axhline(k, c="white", lw=1)
        a.axvline(k, c="white", lw=1)
    a.tick_params(length=0, pad=3)
    cb = fig.colorbar(im, cax=axes(78, 15, 2, 37), ticks=[-0.06, -0.03, 0, 0.03, 0.06])
    cb.ax.tick_params(labelsize=6.45)
    note(48, 10, "Δr (decoupled − original)", 7, S, False, "center")
    b = axes(107, 15, 68, 37)
    x = np.arange(9)
    b.axhline(0, c=S, ls="--", lw=0.7)
    b.axvspan(6.5, 7.5, color=Y, zorder=-3)
    ws = tab("weather_shuffle")
    leg = []
    for mid, lab, c, mk, dx in [
        ("DePhys-ODE", "DePhys-ODE", A, "o", -0.154),
        (MODEL, "DePhysGE", N, "s", 0.154),
    ]:
        z = ws[ws.left == mid].set_index("period").loc[period]
        assert len(z) == 9 and np.allclose(z.delta, z.normal - z.shuffle, atol=0.000002)
        b.errorbar(
            x + dx,
            z.delta,
            yerr=[z.delta - z.lo, z.hi - z.delta],
            fmt=mk,
            color=c,
            ms=3.65,
            capsize=2,
            elinewidth=1,
            mew=0.85,
        )
        leg.append(line(c, lab, mk, "none", ms=4))
    key(141, 10, leg, 2)
    b.set_xticks(x, short)
    b.set_ylabel("Δr (normal − shuffled)")
    b.set_ylim(-0.014, 0.125)
    b.grid(axis="y")
    b.set_yticks([0, 0.03, 0.06, 0.09, 0.12])
    b.set_xlim(-0.55, 8.55)
    means = ws.loc[ws.period == "2018-2024"].set_index("left").delta
    b.text(
        8.35,
        0.116,
        f"7-year mean\n{means['DePhys-ODE']:+.4f}  /  {means[MODEL]:+.4f}",
        ha="right",
        va="top",
        fontsize=6.7,
        color=K,
        linespacing=1.35,
    )
    ci = tab("paired_ci")
    spec = [
        ("DePhysGE w/o MK-GE", "MK-GE"),
        ("DePhysGE w/o SymAMMI", "SymAMMI"),
        ("DePhysGE w/o DePhys-ODE", "DePhys-ODE"),
        ("DePhysGE w/o DualRAG", "DualRAG"),
        ("DePhysGE w/o Imputation (FrozenW)", "Parent alignment"),
    ]
    for left, p in [(23, "2018-2024"), (114, "2025")]:
        a = axes(left, 78, 61, 36)
        a.axvline(0, c=S, lw=0.75, ls="--")
        a.grid(axis="x")
        for j, (mid, name) in enumerate(spec):
            sub = ci[
                (ci.period == p)
                & (ci.metric == "r")
                & (ci.left == mid)
                & (ci.right == MODEL)
            ]
            assert len(sub) == 1
            r = sub.iloc[0]
            dd, lo, hi = r.delta, r.lo, r.hi
            yy = 4 - j
            sig = hi < 0
            a.barh(
                yy,
                dd,
                height=0.52,
                color=C if sig else "#D2DFEC",
                ec="#9C3035" if sig else G,
                lw=0.55,
                zorder=3,
            )
            a.errorbar(
                dd,
                yy,
                xerr=[[dd - lo], [hi - dd]],
                fmt="none",
                ecolor=K,
                elinewidth=1,
                capsize=2.4,
                mew=0.8,
                zorder=4,
            )
            a.text(
                lo - 0.00065 if dd < 0 else hi + 0.00065,
                yy,
                f"{dd:+.4f}".replace("-", "−"),
                ha="right" if dd < 0 else "left",
                va="center",
                fontsize=6.7,
                weight="bold" if sig else "normal",
                color="#992D37" if sig else S,
            )
        a.set_yticks(range(5), [k[1] for k in spec][::-1], fontsize=6.85)
        a.tick_params(axis="y", length=0, pad=3)
        a.set_xlabel("Δr (ablated model − DePhysGE)")
        a.set_xlim(-0.022, 0.011)
        a.set_xticks([-0.02, -0.01, 0, 0.01])
        a.set_ylim(-0.55, 4.55)
    note(52, 73, "2018–2024  ·  189 environments", 6.9, S, False, "center")
    for x in [3.5, 94.5]:
        note(x, 73, "Removed", 6.8, K, True)
    note(145, 73, "Post hoc analysis  ·  24 environments", 6.9, S, False, "center")
    key(
        88,
        61,
        [patch(C, "95% CI below zero"), patch("#D2DFEC", "95% CI includes zero")],
        2,
        fontsize=6.75,
    )
    out(5)


def fig6():
    page(6)
    title(2, 4, "A", "Fusion weights and shrinkage")
    title(95, 4, "B", "Absolute yield calibration")
    w = tab("annual_weights")
    w = w[w.model == MODEL]
    wts = w.pivot(index="year", columns="atom", values="weight").loc[
        yrs, ["MK-GE", "SymAMMI", "DePhys-ODE", "DualRAG"]
    ]
    lam = w.drop_duplicates("year").set_index("year").loc[yrs, "shrink"].values
    assert np.allclose(lam, np.arange(8) / (6 + np.arange(8))) and np.allclose(
        wts.sum(1), 1
    )
    a = axes(13, 19, 64, 41)
    b = axes(107, 19, 68, 41)
    palette = [N, B, A, P]
    a.stackplot(
        yrs, *wts.values.T, colors=palette, alpha=0.91, edgecolor="white", lw=0.4
    )
    a.set_ylim(0, 1)
    a.set_xlim(2018, 2025)
    a.set_xticks(yrs, yrs, fontsize=6.55)
    a.set_ylabel("Branch weight")
    a.axvline(2024.5, color="white", ls="--", lw=1, zorder=3)
    r = a.twinx()
    r.set_ylim(0, 0.60)
    r.spines["right"].set_visible(True)
    r.set_yticks(np.arange(7) / 10)
    r.set_ylabel("Shrinkage factor λ", labelpad=2)
    r.plot(
        yrs,
        lam,
        "o-",
        lw=1.2,
        color="#131D2A",
        mec="white",
        mew=0.7,
        ms=4.5,
        clip_on=False,
        path_effects=[effects.withStroke(linewidth=2.15, foreground="white")],
    )
    key(
        45,
        12,
        [
            patch(c, l)
            for c, l in zip(palette, ["MK-GE", "SymAMMI", "DePhys-ODE", "DualRAG"])
        ]
        + [line(K, "Shrinkage")],
        3,
        fontsize=6.8,
    )
    cal = tab("calibration")
    v = cal.pivot(index="period", columns="model", values="rmse").loc[period]
    b.axvspan(6.5, 7.5, color=Y, zorder=-3)
    b.axvline(7.5, c=S, ls="--", lw=0.8)
    legs = []
    for j, (mid, lab, c, m, ls) in enumerate(
        [
            ("Single-Baseline", "Single-Baseline", "#738AA1", "v", "--"),
            ("OOF-Adaptive", "OOF-Adaptive", A, "s", "-."),
            ("Dual-Baseline", "Dual-Baseline", T, "o", "-"),
        ]
    ):
        st = dict(
            marker=m,
            ls=ls,
            color=c,
            ms=[4.25, 5.25, 3.75][j],
            lw=[1.15, 1.05, 1.5][j],
            mew=[0.5, 0.9, 0.45][j],
            mec=c if j == 1 else "white",
            mfc="white" if j == 1 else c,
            zorder=3 + j,
        )
        legs += b.plot(np.arange(7), v[mid].values[:7], label=lab, **st)
        b.plot([7, 8], v[mid].values[7:], **{**st, "ls": "none"})
    key(141, 12, legs, 2, fontsize=6.7)
    b.set_ylabel("Yield RMSE (Mg/ha)")
    b.set_ylim(2.11, 3.25)
    b.set_xlim(-0.45, 8.55)
    b.set_xticks(range(9), short)
    b.grid(axis="y")
    r25 = v.loc["2025", "Dual-Baseline"]
    dr = r25 - v.loc["2025", "Single-Baseline"]
    bias = cal.loc[
        (cal.period == "2025") & (cal.model == "Dual-Baseline"), "bias"
    ].item()
    anno = f"2025 RMSE  {r25:.4f}\nChange  {dr:+.4f}\nBias  {bias:+.4f}".replace(
        "-", "−"
    )
    b.annotate(
        anno,
        xy=(8, r25),
        xytext=(5.34, 2.165),
        textcoords="data",
        ha="left",
        va="bottom",
        color="#12665E",
        fontsize=6.5,
        linespacing=1.22,
        arrowprops=dict(arrowstyle="->", color=T, lw=0.75, shrinkB=3),
        bbox=dict(boxstyle="round,pad=.24", fc="#F1FAF6", ec=T, lw=0.45),
    )
    out(6)


def render(directory):
    global PA, OUT
    PA = safe(directory)
    OUT = safe(directory / "figures")
    OUT.mkdir()
    from . import supplement

    for f in [fig1, fig2, fig5, fig6, supplement.s1]:
        f()
    from . import figure3, figure4, figureS2

    for module in [figure3, figure4, figureS2]:
        module.main(str(PA), str(OUT))
    assert len(list(OUT.glob("*.tif"))) == 8
