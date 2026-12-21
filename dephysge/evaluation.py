import numpy as np
import pandas as pd


def corr(a, b):
    if len(a) < 10:
        return np.nan
    x = a - a.mean()
    y = b - b.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return x @ y / d if d > 1e-12 else np.nan


def score(y, env, seen, target, values):
    rows = []
    for e in np.unique(env):
        i = np.flatnonzero(env == e)
        a = i[seen[i]]
        b = i[~seen[i]]
        n = len(i)
        k = (n + 9) // 10
        top = np.argsort(-target[i], kind="stable")[:k]
        for m, (v, cal) in values.items():
            err = cal[i] - target[i]
            rows.append(
                dict(
                    year=y,
                    env=e,
                    model=m,
                    n=n,
                    r=corr(target[i], v[i]),
                    cv0=corr(target[a], v[a]),
                    cv1=corr(target[b], v[b]) if y not in (2021, 2023) else np.nan,
                    top10=np.isin(top, np.argsort(-v[i], kind="stable")[:k]).mean(),
                    rmse=np.sqrt(np.mean(err**2)),
                    bias=err.mean(),
                )
            )
    return pd.DataFrame(rows)


MAIN = "DePhysGE"
MODELS = [
    "GBLUP",
    "GBLUP-G×E",
    "RKHS-G×E",
    "BayesB",
    "CatBoost",
    "LightGBM",
    "TabM",
    "mm + ZSEMF",
    "MegaSEM",
    MAIN,
]


def paired(frame, metric, left, right, known=False):
    v = frame.pivot(index=["year", "env"], columns="model", values=metric).sort_index()
    delta = (v[left] - v[right]).dropna()
    bootstrap = []
    point = []
    for y, sub in [(0, delta)] if known else delta.groupby(level=0):
        a = sub.values
        seed = 20261214 + (int(y) if y and y != 2025 else 0)
        draw = np.random.default_rng(seed).integers(len(a), size=(5000, len(a)))
        bootstrap.append(a[draw].mean(axis=1))
        point.append(a.mean())
    lo, hi = (
        np.quantile(np.mean(bootstrap, axis=0), [0.025, 0.975])
        if point
        else (np.nan, np.nan)
    )
    return dict(
        metric=metric,
        left=left,
        right=right,
        delta=np.mean(point) if point else np.nan,
        lo95=lo,
        hi95=hi,
        wins=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        losses=int((delta < 0).sum()),
        n_env=len(delta),
        draws=5000 if point else 0,
    )


def table(h, cv, out):
    hist = h[h.year < 2025]
    test = h[h.year == 2025]
    assert set(h.model) == set(cv.model) == set(MODELS)
    for f, n, count in ((hist, 87871, 189), (test, 10694, 24)):
        assert not f.duplicated(["year", "env", "model"]).any()
        assert (
            f.groupby("model").n.sum().eq(n).all()
            and f.groupby("model").size().eq(count).all()
        )
        assert f.groupby(["year", "env"]).model.nunique().eq(10).all()
        assert f.groupby(["year", "env"]).n.nunique().eq(1).all()
    assert hist.groupby("model").cv1.count().eq(131).all()
    fields = ["r", "cv0", "cv1", "top10", "rmse", "bias"]
    annual = h.groupby(["model", "year"])[fields].mean().reset_index()
    annual = annual.merge(
        h.groupby(["model", "year"])
        .agg(keys=("n", "sum"), envs=("env", "size"), unseen_envs=("cv1", "count"))
        .reset_index()
    )
    rows = []
    pairs = []
    for m in MODELS:
        row = {"model": m}
        for label in ["G+E+", "G-E+"]:
            group = cv[cv.split == label]
            v = group[group.model == m]
            assert v.n.sum() == (87849 if label == "G+E+" else 87871) and len(v) == 189
            for met in ["r", "Top10", "RMSE", "Bias"]:
                row[label + "_" + met] = v[met].mean()
            if m != MAIN:
                pairs.append(dict(period=label, **paired(group, "r", MAIN, m, True)))
        for lab, period in [("2018-2024", hist), ("2025", test), ("2018-2025", h)]:
            means = period[period.model == m].groupby("year")[fields].mean().mean()
            for key in fields:
                if key == "cv1" and lab != "2018-2024":
                    continue
                if lab == "2018-2025" and key in ("cv0", "cv1"):
                    continue
                row[
                    lab
                    + "_"
                    + dict(
                        cv0="G+E-_r",
                        cv1="G-E-_r",
                        rmse="RMSE_Dual-Baseline",
                        bias="Bias_Dual-Baseline",
                    ).get(key, key)
                ] = means[key]
            if m != MAIN:
                for key in {
                    "2018-2024": ["r", "cv0", "cv1"],
                    "2025": ["r", "cv0"],
                    "2018-2025": ["r"],
                }[lab]:
                    pairs.append(dict(period=lab, **paired(period, key, MAIN, m)))
        rows.append(row)
    tab = pd.DataFrame(rows)
    ci = pd.DataFrame(pairs)
    assert len(tab) == 10 and len(ci) == 72 and not tab.isna().any().any()
    for name, df in [
        ("table1_leaderboard", tab),
        ("table1_paired_ci", ci),
        ("annual_2018_2025", annual),
    ]:
        df.to_csv(out / (name + ".csv"), index=False)
    return tab, ci


def mechanisms(d, out):
    base = MAIN
    result = []
    cal = []
    for label in [*map(str, range(2018, 2026)), "2018-2024"]:
        data = d[d.year < 2025] if "-" in label else d[d.year == int(label)]
        mean = (
            data.groupby(["year", "model"])[["r", "rmse", "bias"]]
            .mean()
            .groupby("model")
            .mean()
        )
        for k in (base, "OOF-Adaptive", "Single-Baseline"):
            cal.append(
                dict(
                    period=label,
                    model="Dual-Baseline" if k == base else k,
                    rmse=mean.loc[k, "rmse"],
                    bias=mean.loc[k, "bias"],
                )
            )
        for m in data.model.unique():
            if m == base:
                continue
            comparisons = [("vs_main", m, base)]
            if m in ["DePhys-ODE (Weather Shuffle)", "DePhysGE (Weather Shuffle)"]:
                comparisons.append(
                    (
                        "weather",
                        "DePhys-ODE" if m == "DePhys-ODE (Weather Shuffle)" else base,
                        m,
                    )
                )
            if m.endswith(" (Prior)"):
                comparisons.append(("static", m, "DePhysGE (Fixed Prior)"))
            for kind, left, right in comparisons:
                for key in ["r", "cv0", "cv1", "top10", "rmse", "bias"]:
                    stats = paired(data, key, left, right)
                    if left in ("OOF-Adaptive", "Single-Baseline"):
                        stats["right"] = "Dual-Baseline"
                    result.append(
                        dict(
                            period=label,
                            kind=kind,
                            years=int(
                                data[data.model == left]
                                .dropna(subset=[key])
                                .year.nunique()
                            ),
                            normal=mean.loc[left, "r"],
                            shuffle=mean.loc[right, "r"],
                            **stats,
                        )
                    )
    all_ci = pd.DataFrame(result).rename(
        columns={"lo95": "lo", "hi95": "hi", "n_env": "pairs"}
    )
    all_ci.to_csv(out / "paired_ci.csv", index=False)
    all_ci[(all_ci.kind == "weather") & (all_ci.metric == "r")].to_csv(
        out / "weather_shuffle.csv", index=False
    )
    pd.DataFrame(cal).to_csv(out / "calibration.csv", index=False)
    return all_ci
