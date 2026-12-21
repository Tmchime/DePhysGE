import numpy as np
from matplotlib.ticker import FormatStrFormatter

from . import graphics as r
from .graphics import (
    MODEL,
    A,
    B,
    C,
    N,
    P,
    S,
    axes,
    key,
    line,
    note,
    patch,
    tab,
    title,
    yrs,
)

r.stems.extend(
    ["FigS1_Annual_Weight_Shrinkage", "FigS2_Calibration_Bias_KnownEnv_Metrics"]
)
r.heights.extend([119, 86])


def page(i):
    r.page(i)
    # Keep the nearest integral pixel count when Agg floors the canvas size.
    r.fig.set_size_inches(np.nextafter(r.fig.get_size_inches(), np.inf))


def s1():
    w = tab("annual_weights")
    w = w[w.model == MODEL].copy()
    assert len(w) == 32 and not w.duplicated(["year", "atom"]).any()
    assert (w.qp.isna() == (w.year == 2018)).all()
    assert (w.history_n == w.year - 2018).all()
    assert np.allclose(w.shrink, w.history_n / (6 + w.history_n))
    replay = (1 - w.shrink) * w.prior + w.shrink * w.qp.fillna(w.prior)
    residual = (w.weight - replay).abs().groupby(w.year).transform("max")
    assert residual.max() < 1e-6
    assert np.allclose(w.groupby("year").weight.sum(), 1)
    assert np.allclose(w[w.year > 2018].groupby("year").qp.sum(), 1)
    for q in (w.weight, w.qp.fillna(w.prior)):
        assert q.between(w.lower - 1e-9, w.upper + 1e-9).all()
    page(7)
    shade = "#EAF0F6"
    key(
        89,
        5,
        [
            patch(shade, "Allowed range"),
            line(S, "Fixed prior", "", "--"),
            line(C, "Rolling QP estimate", "^", "-."),
            line(N, "Final weight", "o"),
            line(S, "2025 test boundary", "", ":"),
        ],
        5,
        fontsize=7.1,
        columnspacing=1.65,
    )
    specs = [
        (
            "MK-GE",
            "MK-GE",
            N,
            (0.39, 0.81),
            [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
        ),
        ("SymAMMI", "SymAMMI", B, (0.04, 0.30), [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]),
        (
            "DePhys-ODE",
            "DePhys-ODE",
            A,
            (0.04, 0.30),
            [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
        ),
        ("DualRAG", "DualRAG", P, (0.00, 0.26), [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]),
    ]
    for j, (atom, lab, color, lim, ticks) in enumerate(specs):
        x = 2 + 90 * (j % 2)
        y = 13 + 52 * (j // 2)
        title(x, y, "ABCD"[j], lab)
        z = w[w.atom == atom].set_index("year").loc[yrs]
        assert z[["lower", "upper", "prior"]].nunique().max() == 1
        lo, hi, prior = z.iloc[0][["lower", "upper", "prior"]]
        note(
            x + 83,
            y,
            f"Range  {lo:.2f}–{hi:.2f}     Prior  {prior:.2f}",
            7.0,
            S,
            False,
            "right",
        )
        a = axes(x + 12, y + 5, 71, 37.5)
        a.axhspan(lo, hi, facecolor=shade, zorder=-3)
        a.axhline(prior, color=S, ls="--", lw=0.9, zorder=2)
        a.axvline(2024.5, color=S, ls=":", lw=0.9, zorder=1)
        a.plot(
            yrs[1:],
            z.qp.iloc[1:],
            marker="^",
            ms=4.7,
            color=C,
            ls="-.",
            lw=1.15,
            mew=0.4,
            mec="white",
            zorder=3,
        )
        a.plot(
            yrs,
            z.weight,
            marker="o",
            ms=4.5,
            color=color,
            lw=1.65,
            mew=0.6,
            mec="white",
            zorder=4,
        )
        end = z.loc[2025, "weight"]
        a.annotate(
            f"{end:.3f}",
            (2025, end),
            xytext=(0, 7 if j != 3 else -12),
            textcoords="offset points",
            ha="center",
            weight="bold",
            fontsize=7.3,
            color=color if j != 2 else "#A75109",
            path_effects=[r.effects.withStroke(linewidth=1.7, foreground="white")],
        )
        a.set_xticks(yrs, yrs, fontsize=6.9)
        a.set_yticks(ticks)
        a.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        a.set(xlim=(2017.6, 2025.66), ylim=lim, ylabel="Fusion weight")
        a.grid(axis="y", lw=0.45, color="#CFDAE5")
    note(
        89,
        115.8,
        "The 2018 weights equal the prior. Rolling quadratic programming (QP) uses earlier validation years only.",
        6.9,
        S,
        False,
        "center",
    )
    r.out(7)
