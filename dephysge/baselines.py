import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction import FeatureHasher

from .common import climate, z
from .kernels import hydrate_parents

TASK_ROOT = Path(__file__).resolve().parents[1]
C = TASK_ROOT / "native"


def marker_data(year, train, checked_array, compact=False):
    dose = np.asarray(checked_array(year, "genotype_dosage"), dtype=np.float32)
    het = np.asarray(checked_array(year, "genotype_het"), dtype=np.float32)
    refs = np.unique(train.geno_idx.to_numpy())
    ref = dose[refs]
    var = ref.var(0)
    indices = (
        np.sort(np.argsort(-var, kind="stable")[:128])
        if compact
        else np.arange(dose.shape[1])
    )
    dose = dose[:, indices]
    het = het[:, indices]
    dose = (dose - ref[:, indices].mean(0)) / np.sqrt(var[indices]).clip(0.03)
    het = het - het[refs].mean(0)
    x = np.concatenate([dose, het], axis=1).clip(-8, 8).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite genetic input")
    return x


def compact(year, train, target, geno, seed, arr, kernel=False):
    markers = marker_data(year, train, arr, compact=False)
    refs = np.unique(train.geno_idx)
    axes = PCA(
        n_components=min(48, len(refs) - 1, markers.shape[1]),
        svd_solver="randomized",
        random_state=seed,
    ).fit(markers[refs])
    scaled = axes.transform(markers) / np.sqrt(axes.explained_variance_).clip(0.01)
    if kernel:
        from scipy.linalg import eigh
        from scipy.spatial.distance import cdist

        dose = markers[:, : markers.shape[1] // 2].astype("d")
        d = cdist(dose, dose[refs], "sqeuclidean")
        scale = np.median(d[refs][np.triu_indices(len(refs), 1)])
        K = np.exp(-d / (2 * max(scale, 1e-6)))
        center = K[refs].mean(0)
        K = K - center - K.mean(1)[:, None] + center.mean()
        w, v = eigh(K[refs], subset_by_index=(max(0, len(refs) - 128), len(refs) - 1))
        scaled = K @ (v / np.sqrt(w.clip(1e-8)))
        assert scaled.shape[1] == 128 and np.isfinite(scaled).all()
        print("Genomic features", scaled.shape)
    parents = hydrate_parents(train, target, geno)
    codes = [
        [str(x) for x in (p, q) if isinstance(x, str) and x] if not broken else []
        for p, q, broken in zip(
            parents.parent1, parents.parent2, parents.parent_conflict
        )
    ]
    extra = (
        FeatureHasher(n_features=24, input_type="string", alternate_sign=True)
        .transform(codes)
        .toarray()
    )
    return np.column_stack([scaled.clip(-8, 8), extra]).astype(np.float32)


def trees(tr, t, g, e, y, s, arr):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor

    G = compact(y, tr, t, g, s, arr)
    E = climate(arr(y, "fixed_stage_weather"), e, y)

    def design(d):
        return np.column_stack([G[d.geno_idx], E[d.env_idx]])

    X = design(tr)
    Y = z(tr.yield_mgha, tr)
    models = [
        LGBMRegressor(
            n_estimators=600,
            num_leaves=31,
            learning_rate=0.035,
            min_child_samples=45,
            reg_lambda=2.0,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=s,
            n_jobs=1,
            verbosity=-1,
        ),
        CatBoostRegressor(
            iterations=600,
            learning_rate=0.035,
            depth=6,
            random_seed=s,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        ),
    ]
    return [z(model.fit(X, Y).predict(design(t)), t) for model in models]


def bayes(tr, t, g, y, arr, missing, log, cache, exe):
    miss = missing[t.geno_idx.values]
    # Use exact Gaussian sufficient statistics for repeated records of a hybrid.

    marks = pd.read_csv((cache / "400kmarkers.csv"))
    ids = pd.Index(np.load((cache / "400kids.npy"), allow_pickle=False))
    pos = ids.get_indexer(g.geno_id)
    assert np.array_equal(missing, pos < 0)
    eligible = arr(y, "HD_markers")
    assert len(eligible) >= 15000
    order = (
        marks.iloc[eligible].sort_values(["chr", "pos"], kind="stable").index.to_numpy()
    )
    idx = order[np.linspace(0, len(order) - 1, 15000, dtype=int)]
    assert len(np.unique(idx)) == 15000
    raw = np.memmap(
        (cache / "400k.bin"), mode="r", dtype="u1", shape=(len(marks), len(ids))
    )
    X = raw[idx][:, pos].astype("f")
    X[:, missing] = np.nan
    X[X > 2] = np.nan
    refs, inv, cnt = np.unique(tr.geno_idx, return_inverse=True, return_counts=True)
    mu = np.nanmean(X[:, refs], axis=1)
    sd = np.nanstd(X[:, refs], axis=1)
    assert (sd > 1e-4).all()
    X -= mu[:, None]
    X /= sd[:, None]
    np.nan_to_num(X, copy=False)
    scores = z(tr.yield_mgha, tr)
    means = np.bincount(inv, weights=scores) / cnt
    within = np.sum((scores - means[inv]) ** 2)
    root = np.sqrt(cnt)
    # Stream the weighted design. Do not persist training genotypes or phenotypes.
    proc = subprocess.Popen(
        [str(exe), str(len(refs)), str(len(tr))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        for a in [root, root * means]:
            proc.stdin.write(np.ascontiguousarray(a, dtype="<f8").tobytes())
        for j in range(0, len(idx), 256):
            proc.stdin.write(
                np.ascontiguousarray(X[j : j + 256, refs] * root, dtype="<f8").tobytes()
            )
        proc.stdin.write(np.array([within], dtype="<f8").tobytes())
        proc.stdin.close()
        values = np.frombuffer(proc.stdout.read(), dtype="<f8")
        assert (
            proc.wait() == 0 and values.shape == (15002,) and np.isfinite(values).all()
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    log.update(
        markers=15000,
        selected_sha=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
        mean_active=values[-1],
        residual_var=values[-2],
        draws=400,
    )
    pred = (values[:-2] @ X)[t.geno_idx.to_numpy()]
    assert (pred[miss] == 0).all()
    return z(pred, t)


def competition(tr, t, g, y, arr, missing, log, kind, f, W):
    W.mkdir()
    miss = missing[t.geno_idx.values]
    dose = arr(y, "genotype_dosage")
    assert dose.shape == (len(g), log["markers"]) and np.isfinite(dose).all()
    refs = np.unique(tr.geno_idx)
    refs = refs[~missing[refs]]
    assert len(refs) > 100
    from scipy.linalg import eigh
    from scipy.spatial.distance import cdist

    d = cdist(dose, dose[refs])
    sc = d[refs].sum() / (len(refs) * (len(refs) - 1))
    phi = 0.75 if kind == "mega" else 1.0
    d *= -phi / sc
    np.exp(d, out=d)
    ev, v = eigh(d[refs], check_finite=True)
    mask = ev > 1e-8
    x = d @ v[:, mask][:, ::-1]
    np.testing.assert_allclose(x[refs], v[:, mask][:, ::-1] * ev[mask][::-1], atol=1e-6)
    x[missing] = 0
    log.update(phi=phi, components=x.shape[1])
    for n, b in [("basis", x), ("dose", dose)]:
        np.asarray(b, dtype="<f4").tofile((W / n))
    a = tr.loc[
        ~missing[tr.geno_idx.values], ["env_id", "geno_idx", "yield_mgha"]
    ].copy()
    a.columns = ["Env", "Hybrid", "Yield_Mg_ha"]
    a.Hybrid += 1
    a.to_csv((W / "plots"), index=False)
    b = t[["env_id", "geno_idx"]].copy()
    b.columns = ["Env", "Hybrid"]
    b.Hybrid += 1
    b["missing"] = miss.astype(int)
    b.to_csv((W / "roster"), index=False)
    env = dict(os.environ, TASK_ROOT=str(TASK_ROOT), C=str(C))
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            str(C / "comp.R"),
            kind,
            str(len(g)),
            str(x.shape[1]),
            str(dose.shape[1]),
            str(int(f <= 10)),
        ],
        cwd=W,
        env=env,
        check=True,
    )
    diag = pd.read_csv((W / "diagnostics.csv")).iloc[0].to_dict()
    assert np.isfinite(list(diag.values())).all()
    log.update(diag)
    raw = np.fromfile((W / "out"), "<f8")
    assert len(raw) == len(t) and np.allclose(raw[miss], 0.0)
    return z(raw, t)
