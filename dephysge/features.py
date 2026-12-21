import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.sparse import csr_matrix, hstack
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from .common import calibrator, norm, z


def status(tr, t):
    counts = t.geno_id.map(tr.geno_id.value_counts()).fillna(0).values
    parents = set(pd.concat([tr.parent1, tr.parent2]).dropna())
    n = t.parent1.isin(parents).values.astype(int) + t.parent2.isin(
        parents
    ).values.astype(int)
    assert np.array_equal(counts > 0, t.cv_group.eq("CV0").values)
    return np.column_stack([counts > 0, n / 2, np.log1p(counts)]).astype("f")


def features(y, e, arr):
    raw = arr(y, "weather")
    w = arr(y, "extra")
    lat, lon = np.radians(e[["Latitude", "Longitude"]].values).T
    return np.c_[
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat),
        raw[:, :, [7, 8, 9, 10, 11, 12, 13]].mean(1),
        w[:, :, :3].mean(1),
    ]


def eco(y, e, k, arr):
    h = e.year.values < y
    X = norm(features(y, e, arr), h).astype("d")
    lab = cut_tree(linkage(X[h], method="ward"), n_clusters=k).ravel()
    order = sorted(
        range(k),
        key=lambda i: (
            e.Latitude.values[h][lab == i].mean(),
            e.Longitude.values[h][lab == i].mean(),
        ),
    )
    ctr = np.array([X[h][lab == i].mean(0) for i in order])
    d = cdist(X, ctr, "sqeuclidean")
    return softmax(-d / max(1.0, np.median(d[h].min(1)) * 2), axis=1).astype("f")


def parent(tr, t, e, y, lams, arr):
    # Separate role intercepts and role-specific interactions. No label from the predicted year.
    P = eco(y, e, 4, arr)
    enc = []
    for col in ["parent1", "parent2"]:
        ids = pd.Index(tr[col].dropna().unique())
        idx = ids.get_indexer(pd.concat([tr[col], t[col]]))
        rows = np.flatnonzero(idx >= 0)
        H = csr_matrix(
            (np.ones(len(rows)), (rows, idx[rows])), shape=(len(idx), len(ids))
        )
        enc.append(H)
    p = P[np.r_[tr.env_idx.values, t.env_idx.values]]
    H = hstack(enc, format="csr")
    M = hstack([H] + [H.multiply(x[:, None]) for x in p.T], format="csr")
    Y = z(tr.yield_mgha, tr)
    vals = {}
    for lam in lams:
        model = Ridge(alpha=lam, solver="lsqr", tol=1e-6).fit(M[: len(tr)], Y)
        vals[lam] = z(model.predict(M[len(tr) :]), t)
    return t, vals, status(tr, t)[:, 1] * 2


def align(v, t, miss, offset):
    x = np.array(v, dtype=float)
    for i in t.groupby("env_idx").indices.values():
        hit = i[~miss[i]]
        un = i[miss[i]]
        if not len(un):
            continue
        assert len(hit) > 1
        x[un] = x[hit].mean() + x[hit].std(ddof=1) * offset[un]
    return z(x, t)


def environment(y, e, arr, soil):
    h = e.year.values < y
    cols = [
        "1:1 Soil pH",
        "Organic Matter LOI %",
        "Nitrate-N ppm N",
        "Potassium ppm K",
        "% Sand",
        "% Silt",
        "% Clay",
        "CEC/Sum of Cations me/100g",
    ]
    s = pd.read_csv(soil, usecols=["Env"] + cols, encoding_errors="replace")
    s = (
        s[s.Env.isin(e.env_id)]
        .set_index("Env")[cols]
        .apply(pd.to_numeric, errors="coerce")
        .groupby(level=0)
        .mean()
        .reindex(e.env_id)
    )
    w = arr(y, "weather")
    ext = arr(y, "extra")
    f = np.concatenate([w[:, :, [0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 13]], ext], 2)
    stage = np.digitize(np.cumsum(w[:, :, 7], 1), [620, 900])
    blocks = [
        np.einsum("ij,ijk->ik", stage == k, f) / (stage == k).sum(1)[:, None].clip(1)
        for k in range(3)
    ]
    x = norm(
        np.column_stack([*blocks, e[["Latitude", "Longitude", "doy", "irr"]], s]), h
    )
    x[:, x[h].std(0) < 1e-5] = 0
    pca = PCA(n_components=min(12, h.sum() - 1, x.shape[1]), svd_solver="full").fit(
        x[h]
    )
    pc = norm(pca.transform(x), h)
    lab = cut_tree(linkage(x[h].astype("d"), method="ward"), n_clusters=4).ravel()
    centers = np.array([x[h][lab == i].mean(0) for i in range(4)])
    dist = cdist(x, centers, "sqeuclidean")
    P = softmax(-dist / max(np.median(dist[h].min(1)), 1.0), axis=1)
    return x, pc, P, pca.explained_variance_ratio_, s.notna().any(axis=1).values


def panel(y, g, arr, cache):
    ids = pd.Index(np.load(cache / "400kids.npy"))
    pos = ids.get_indexer(g.geno_id)
    raw = np.memmap(cache / "400k.bin", dtype="u1", mode="r").reshape(-1, len(ids))
    ix = arr(y, "HD_markers")
    count = np.zeros(len(g))
    het = count.copy()
    for a in range(0, len(ix), 512):
        b = raw[ix[a : a + 512]][:, pos]
        count += (b <= 2).sum(0)
        het += (b == 1).sum(0)
    return pos >= 0, het / count.clip(1)


def prep(y, tr, t, g, e, arr, cache, soil):
    h = np.unique(tr.geno_idx)
    matched, het = panel(y, g, arr, cache)
    spec = np.asarray(arr(y, "HDspec"), float)
    assert len(spec) == len(g) and np.isfinite(spec).all()
    known = h[matched[h]]
    assert len(known) > 20
    # One dictionary across both roles. Each hybrid contributes at most once per parent.
    names = g.geno_id.str.extract(r"^\s*([^/]+?)\s*/\s*([^/]+?)\s*$")
    ids = pd.factorize(names.values.ravel())[0].reshape(-1, 2) + 1
    mat = np.zeros((ids.max() + 1, 32))
    cnt = np.zeros(len(mat))
    for j in (0, 1):
        k = known[(ids[known, j] > 0) & ((j == 0) | (ids[known, 0] != ids[known, 1]))]
        np.add.at(mat, ids[k, j], spec[k, :32])
        np.add.at(cnt, ids[k, j], 1)
    own = np.isin(np.arange(len(g)), known)[:, None] & (ids > 0)
    n = cnt[ids] - own
    assert n.min() >= 0
    par = (mat[ids] - spec[:, None, :32] * own[:, :, None]) / n[:, :, None].clip(1)
    # Missing HD never passes as a synthetic historical average genotype.
    X = norm(np.c_[spec, het], known)
    X[~matched] = 0
    par = np.concatenate([par, np.log1p(n)[:, :, None]], axis=2)
    E, PC, W, frac, soil = environment(y, e, arr, soil)
    allrows = pd.concat([tr, t], ignore_index=True)
    freq = np.zeros(len(allrows))
    for yr, ix in allrows.groupby("year").indices.items():
        freq[ix] = (
            allrows.geno_id.iloc[ix]
            .map(tr.geno_id[tr.year < yr].value_counts())
            .fillna(0)
        )

    return dict(
        X=X,
        P=par,
        E=E,
        freq=np.c_[np.log1p(freq), freq > 0],
        matched=matched,
        hist=np.arange(2014, y),
    )


def calibration(tr, t, e, y, arr):
    from lightgbm import LGBMRegressor

    b = tr.groupby("env_idx").yield_mgha.agg(["mean", "std"])
    h = b.index.values
    q = t.env_idx.values
    v = b["mean"].values
    site = e.site.values
    yr = e.year.values
    prior = []
    recent = []
    for i in range(len(e)):
        ok = yr[h] < yr[i]
        same = site[h] == site[i]
        prior.append(
            (v[ok & same].sum() + 4 * v[ok].mean()) / (4 + (ok & same).sum())
            if ok.any()
            else np.nan
        )
        w = 0.7 ** (y - 1 - yr[h])
        recent.append(
            (np.sum(v * w * same) + 4 * np.average(v, weights=w)) / (4 + sum(w * same))
        )
    X = norm(np.c_[arr(y, "xenv"), prior], h)
    mu, sd, _ = calibrator(tr, X, True)
    x = norm(np.c_[X, features(y, e, arr)], h)
    trend = np.polyval(np.polyfit(yr[h] - y, v, 1), yr - y)
    target = v - trend[h]
    lgb = LGBMRegressor(
        n_estimators=90,
        learning_rate=0.04,
        num_leaves=7,
        min_child_samples=10,
        n_jobs=1,
        random_state=42,
        verbosity=-1,
    )
    trend = (
        trend
        + 0.5
        * (Ridge(64).fit(x[h], target).predict(x) + lgb.fit(x[h], target).predict(x))
    )[q]
    recent = np.array(recent)[q]
    return np.column_stack([mu[q], sd[q], recent, trend])


def offsets(tr, t, e, y, arr, ids, prev):
    a = tr[tr.year < y - 1].reset_index(drop=True)
    b = tr[tr.year == y - 1].reset_index(drop=True)
    b["cv_group"] = np.where(b.geno_id.isin(a.geno_id), "CV0", "CV00")
    _, grid, n = parent(a, b, e[e.year < y], y - 1, [1.0, 10.0, 100.0, 1000.0], prev)
    valid = (n > 0) & ~b.geno_id.isin(ids).values
    if not valid.any():
        valid = n > 0
    ii = [i[valid[i]] for i in b.groupby("env_id").indices.values() if valid[i].any()]
    assert ii
    target = z(b.yield_mgha, b)
    _, lam, gamma = min(
        (np.mean([np.mean((scale * x[i] - target[i]) ** 2) for i in ii]), l, scale)
        for l, x in grid.items()
        for scale in [0.3, 0.5]
    )
    _, est, n = parent(tr, t, e, y, [lam], arr)
    return gamma * np.where(n > 0, est[lam], 0.0), lam, gamma
