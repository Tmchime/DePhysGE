import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd

from . import baselines, data, features, fusion, kernels, retrieval
from .common import z
from .data import KEY
from .evaluation import score


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(
            value, f, indent=2, allow_nan=False, ensure_ascii=False, default=float
        )


def fit_fold(path, cache, f, checkpoint, exe):
    import torch

    from .networks import coupled, linear_sym, physical, symmetric
    from .tabm import tabm

    torch.set_num_threads(1)
    known = f <= 10
    y = 2025 if known else f
    tr, t, g, e = data.split(cache, f)
    assert not {"yield_mgha", "Pollen_DAP_days", "Silk_DAP_days"} & set(t)
    dest = cache / str(f)
    dest.mkdir()
    data.weather(2024 if known else y, e, dest, cache)
    missing = data.panel("HD", dest, cache, tr, g)

    def arr(year, name):
        return np.load(dest / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    def kernel(a, b, kind, seed):
        return kernels.predict(a, b, g, e, kind, seed, y, arr, missing)

    def anchor(a, b):
        return np.column_stack(
            [
                kernel(a, b, "main_anchor", 42)[0],
                *kernel(a, b, "interaction_anchor", 42),
            ]
        )

    base = anchor(tr, t)

    def anchors(d, values):
        out = d[KEY].copy()
        out[["main", "full", "line"]] = values
        return out

    anchors(t, base).to_csv(dest / "anchors.csv", index=False)
    if f in (2016, 2017):
        return
    if known:
        bank = retrieval.crossfit(tr, t, f, anchor)
    else:
        old = pd.concat(
            [
                pd.read_csv(cache / str(v) / "anchors.csv", dtype={"geno_id": str})
                for v in range(2016, y)
            ]
        )
        bank = (
            tr[KEY]
            .merge(old, on=KEY, how="left", validate="1:1", sort=False)[
                ["main", "full", "line"]
            ]
            .values
        )
    bank = np.vstack([bank, base])
    assert np.isfinite(bank[len(tr) :]).all()
    low = data.panel("2k", dest, cache, tr, g)
    ids = np.load(cache / "400kids.npy")
    prev = lambda h, name: (
        arr(h, name)
        if known
        else np.load(cache / str(y - 1) / (name + ".npy"), allow_pickle=False)
    )
    off, lam, gamma = features.offsets(tr, t, e, y, arr, ids, prev)
    miss = missing[t.geno_idx.values]
    d = features.prep(
        y, tr, t, g, e, arr, cache, next(path.glob("3_Training_Soil*.csv"))
    )
    bundle = (tr, t, g, e, d)
    raw = {}
    log = {
        "fold": f,
        "train": len(tr),
        "test": len(t),
        "lambda": lam,
        "gamma": gamma,
        "n_missing": int(miss.sum()),
        "hd_markers": len(arr(y, "HD_markers")),
    }
    seeds = range(42, 45)
    ten = range(42, 52)

    def average(items):
        return z(np.mean(list(items), axis=0), t)

    raw["GBLUP"] = kernel(tr, t, "GBLUP", 42)[0]
    for name in ("GBLUP-G×E", "MK-GE"):
        raw[name] = average(kernel(tr, t, name, s)[0] for s in ten)
    raw["RKHS-G×E"] = average(
        kernels.rk(tr, t, e, y, s, arr, missing, log) for s in ten
    )
    raw["BayesB"] = baselines.bayes(tr, t, g, y, arr, missing, log, cache, exe)
    for kind, label in [("mega", "MegaSEM"), ("mm", "mm + ZSEMF")]:
        diag = {"markers": len(arr(y, "2k_markers"))}
        raw[label] = baselines.competition(
            tr, t, g, y, arr, low, diag, kind, f, dest / kind
        )
        log[kind] = diag
    light, cat = zip(*(baselines.trees(tr, t, g, e, y, s, arr) for s in seeds))
    raw["LightGBM"] = average(light)
    raw["CatBoost"] = average(cat)
    raw["TabM"] = average(tabm(tr, t, e, y, s, arr, "cuda") for s in seeds)
    torch.cuda.empty_cache()
    rag, _ = zip(
        *(retrieval.retrieve(tr, t, y, s, arr, bank, checkpoint, known) for s in seeds)
    )
    raw["DualRAG"] = np.mean(rag, 0) if known else average(rag)

    raw["SymAMMI"] = np.mean(
        [z(symmetric(y, s, bundle, arr)["raw"], t) for s in seeds], 0
    )
    lin = [physical(y, s, bundle, arr) for s in seeds]
    raw["DePhys-ODE"] = np.mean([v["raw"] for v in lin], 0)
    if not known:
        raw["DePhys-ODE (Weather Shuffle)"] = np.mean([v["shuffle"] for v in lin], 0)
        raw["CoupledPhys-ODE"] = np.mean(
            [coupled(y, s, bundle, arr)["raw"] for s in seeds], 0
        )
        raw["SymAMMI-LinMain"] = np.mean(
            [linear_sym(y, s, bundle, arr)["raw"] for s in seeds], 0
        )
        cal = features.calibration(tr, t, e, y, arr)
        for k in ("main", "dev"):
            log[k + "_variance"] = np.mean(
                [
                    np.var(v[k][i].astype(float))
                    for v in lin
                    for i in t.groupby("env_id").indices.values()
                ]
            )

    else:
        stats = tr.groupby("env_id").yield_mgha.agg(["mean", "std"])
        cal = stats.loc[t.env_id].values
    assert all(np.isfinite(v).all() for v in list(raw.values()) + [off, cal])
    np.savez(dest / "raw.npz", **raw, off=off, miss=miss, cal=cal)
    t[KEY + ["cv_group"]].to_csv(dest / "keys.csv", index=False)
    write(dest / "diagnostics.json", log)


def load_fold(cache, n):
    t = pd.read_csv(cache / str(n) / "keys.csv", dtype={"geno_id": str})
    with np.load(cache / str(n) / "raw.npz", allow_pickle=False) as f:
        raw = dict(f)
    return t, raw, raw.pop("miss"), raw.pop("off"), raw.pop("cal")


def export(run, t, values, cal):
    frame = t[KEY + ["cv_group"]].copy()
    for name, v in values.items():
        frame[name] = v
        frame["abs_" + name] = cal[name]
    assert np.isfinite(frame.iloc[:, 4:].values).all()
    return frame


def assemble(run):
    cache = run / "cache"
    hist = pd.read_csv(cache / "traits.csv", dtype={"Hybrid": str}).rename(
        columns={
            "Env": "env_id",
            "Year": "year",
            "Hybrid": "geno_id",
            "Yield_Mg_ha": "obs",
        }
    )
    hist = hist[hist.year < 2025][KEY + ["obs"]]
    history = {k: [] for k in ("main", "raw", "coupled", "dual")}
    scores = []
    weights = {}
    prior_r = {}
    losses = []
    grid = np.linspace(0, 1, 5)
    correlations = []
    for y in range(2018, 2026):
        t, raw, miss, off, cal = load_fold(cache, y)
        assert t.year.eq(y).all()
        values, mats, weights[y] = fusion.assemble(t, raw, miss, off, history, False)
        matrix = pd.DataFrame(
            {k: values[k] for k in fusion.ATOMS + ["CoupledPhys-ODE"]}
        )
        per_env = [
            matrix.iloc[ix].corr().values for ix in t.groupby("env_id").indices.values()
        ]
        correlations.append(np.mean(per_env, axis=0))
        pd.DataFrame(
            correlations[-1], columns=matrix.columns, index=matrix.columns
        ).to_csv(run / f"correlations_{y}.csv")
        mu, sd, recent, trend = cal.T
        absolute = {}
        for name, v in values.items():
            past = prior_r.get(
                {
                    "DePhysGE (Weather Shuffle)": "DePhysGE",
                    "DePhys-ODE (Weather Shuffle)": "DePhys-ODE",
                }.get(name, name),
                [],
            )
            slope = np.clip((0.7 + sum(past)) / (len(past) + 2), 0.01, 1)
            absolute[name] = 0.5 * (recent + trend) + sd * slope * v
        rank = values["DePhysGE"]
        candidates = [absolute["DePhysGE"] + (trend - recent) * (w - 0.5) for w in grid]
        j = (
            min(range(5), key=lambda i: (np.mean(losses, 0)[i], abs(grid[i] - 0.5)))
            if losses
            else 2
        )
        values["OOF-Adaptive"] = values["Single-Baseline"] = rank
        absolute["OOF-Adaptive"] = candidates[j]
        absolute["Single-Baseline"] = mu + 0.35 * sd * rank
        frame = export(run, t, values, absolute)
        frame.to_csv(run / f"{y}.csv", index=False, mode="x")
        if y < 2025:
            target = t.merge(hist, on=KEY, validate="1:1", how="left").obs.to_numpy()
            assert np.isfinite(target).all()
            fusion.observe(history, mats, t, target)
            rows = score(
                y,
                t.env_id.values,
                t.cv_group.eq("CV0").values,
                target,
                {k: (v, absolute[k]) for k, v in values.items()},
            )
            scores.append(rows)
            for k, v in rows.groupby("model").r.mean().items():
                prior_r.setdefault(k, []).append(v)
            losses.append(
                [
                    np.mean(
                        [
                            np.sqrt(np.mean((a[ix] - target[ix]) ** 2))
                            for ix in t.groupby("env_id").indices.values()
                        ]
                    )
                    for a in candidates
                ]
            )
    pd.concat(scores).to_csv(run / "historical.csv", index=False, mode="x")
    write(run / "weights.json", weights)
    corr = np.mean(correlations[:7], axis=0)
    prior = corr[np.ix_([0, 1, 4, 3], [0, 1, 4, 3])]
    pd.DataFrame(corr[:4, :4] - prior, columns=fusion.ATOMS).to_csv(
        run / "correlation_change.csv", index=False
    )
    rows = []
    for year, item in weights.items():
        for i, atom in enumerate(fusion.ATOMS):
            opt = item["DePhysGE"]
            rows.append(
                dict(
                    year=year,
                    history_n=year - 2018,
                    model="DePhysGE",
                    atom=atom,
                    shrink=(year - 2018) / (year - 2012),
                    prior=fusion.PRIOR[i],
                    lower=fusion.BOX[i, 0],
                    upper=fusion.BOX[i, 1],
                    qp=opt["qp"][i] if year > 2018 else np.nan,
                    weight=opt["weight"][i],
                )
            )
    pd.DataFrame(rows).to_csv(run / "annual_weights.csv", index=False)
    data.project(cache, run)
    for start, label in [(1, "G+E+"), (6, "G-E+")]:
        frames = []
        for f in range(start, start + 5):
            t, raw, miss, off, cal = load_fold(cache, f)
            values, _, _ = fusion.assemble(t, raw, miss, off, {}, True)
            absolute = {k: cal[:, 0] + 0.35 * cal[:, 1] * v for k, v in values.items()}
            frames.append(export(run, t, values, absolute))
        allrows = pd.concat(frames).sort_values(KEY).reset_index(drop=True)
        assert len(allrows) == 87871 and not allrows.duplicated(KEY).any()
        allrows.to_csv(run / (label + ".csv"), index=False, mode="x")
        v = allrows[allrows.cv_group.eq("CV0" if start == 1 else "CV00")].merge(
            hist, on=KEY, validate="1:1"
        )
        assert len(v) == (87849 if start == 1 else 87871)
        scored = [
            score(
                year,
                b.env_id.values,
                b.cv_group.eq("CV0").values,
                b.obs.values,
                {m: (b[m].values, b["abs_" + m].values) for m in values},
            )
            for year, b in v.groupby("year")
        ]
        pd.concat(scored).assign(split=label).to_csv(
            run / (label + "_metrics.csv"), index=False, mode="x"
        )
    write(
        run / "predictions.json",
        {"hashes": {p.name: sha(p) for p in run.iterdir() if p.is_file()}},
    )


def train(path, checkpoint, run, split_dir):
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    import inspect
    import platform
    from importlib.metadata import version

    import torch
    from tabpfn import TabPFNRegressor

    if "model_path" not in inspect.signature(TabPFNRegressor).parameters:
        raise RuntimeError("TabPFN with a local v2 model_path is required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    write(
        run / "versions.json",
        dict(
            python=platform.python_version(),
            cuda=torch.version.cuda,
            packages={
                name: version(name)
                for name in [
                    "scipy",
                    "torch",
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "lightgbm",
                    "catboost",
                    "tabpfn",
                ]
            },
        ),
    )
    for name in ["history.csv", "roster.csv"]:
        if not (split_dir / name).is_file():
            raise FileNotFoundError(name)
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            'stopifnot(packageVersion("bWGR") >= "2.2.18")',
        ],
        check=True,
    )
    cache = run / "cache"
    cache.mkdir()
    exe = run / "bayes"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-std=c++14",
            "-fno-math-errno",
            str(baselines.C / "bayes.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    data.prepare(path, cache, split_dir)
    for f in [*range(2016, 2026), *range(1, 11)]:
        print("Fold", f, flush=True)
        start = time.monotonic()
        fit_fold(path, cache, f, checkpoint, exe)
        seconds = round(time.monotonic() - start, 2)
        with (run / "timing.csv").open("a", encoding="utf8") as fp:
            if f == 2016:
                fp.write("fold,seconds\n")
            fp.write(f"{f},{seconds}\n")
        print("Seconds", seconds, flush=True)
    assemble(run)
