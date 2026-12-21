import gzip

import numpy as np
import pandas as pd

from .common import norm
from .weather import RAW, STAGES, block_summary, derive, ra_daily

KEY = ["year", "env_id", "geno_id"]
seed = 20261214


def convert(panel, D, W):
    p = next(D.glob("*" + panel + "Sites.vcf*"))
    with (gzip.open if panel == "400k" else open)(p, "rb") as f:
        for l in f:
            if l.startswith(b"#CHROM"):
                break
        names = l.decode().strip().split("\t")[9:]
        assert len(names) == len(set(names)) == 6277
        np.save(W / (panel + "ids"), names)
        markers = []
        with (W / (panel + ".bin")).open("wb") as o:
            for l in f:
                ch, pos, _, a, b, _, _, _, fmt, s = l.rstrip(b"\n\r").split(b"\t", 9)
                if (
                    a not in (b"A", b"C", b"G", b"T")
                    or b not in (b"A", b"C", b"G", b"T")
                    or a == b
                ):
                    continue
                assert fmt == b"GT" and len(s) == 4 * len(names) - 1
                x = np.frombuffer(s, dtype=np.uint8)
                u, v = x[::4] - 48, x[2::4] - 48
                o.write(
                    np.where((u <= 1) & (v <= 1), u + v, 255).astype("u1").tobytes()
                )
                markers.append((ch.decode(), int(pos)))
        pd.DataFrame(markers, columns=["chr", "pos"]).to_csv(
            W / (panel + "markers.csv"), index=False
        )
        print(panel, len(markers))


def weather(y, env, p, CACHE):
    w = pd.read_csv(CACHE / "weather.csv").set_index(["Env", "day"])
    cols = list(RAW.values()) + [
        "GWETTOP",
        "GWETROOT",
        "GWETPROF",
        "ALLSKY_SFC_PAR_TOT",
        "ALLSKY_SFC_SW_DNI",
    ]
    past = env.year.values < y
    doy = env.doy.to_numpy()[:, None] + np.arange(140)
    idx = pd.MultiIndex.from_arrays(
        [np.repeat(env.env_id, 140), doy.astype(int).ravel()]
    )
    a = (
        w[cols]
        .apply(pd.to_numeric, errors="coerce")
        .groupby(level=[0, 1])
        .mean()
        .reindex(idx)
        .values.reshape(len(env), 140, -1)
    )
    a[a <= -90] = np.nan
    obs = np.isfinite(a)
    mu = np.nanmedian(a[past], axis=0)
    mu = np.where(np.isfinite(mu), mu, np.nanmedian(a[past], axis=(0, 1)))
    assert np.isfinite(mu).all()
    x = np.where(obs, a, mu)
    ra = ra_daily(env.Latitude.values[:, None], doy)
    proxy = 0.16 * np.sqrt((x[:, :, 1] - x[:, :, 0]).clip(0)) * ra
    x[:, :, 3] = np.where(obs[:, :, 3], x[:, :, 3], proxy)
    raw = []
    codes = []
    fixed = []
    for z, o, r in zip(x, obs, ra):
        t, c = derive(z[:, :6], np.where(o[:, :6], 1, 5).astype("u1"), r, 0.0)
        raw.append(t)
        codes.append(c)
        fixed.append(block_summary(t, c > 0, STAGES))
    vals = dict(
        weather=raw,
        weather_observed=np.array(codes) == 1,
        weather_valid=np.array(codes) > 0,
        fixed_stage_weather=fixed,
        extra=x[:, :, 6:].astype("f"),
        daily_day=doy.astype("i"),
        radproxy=proxy.astype("f"),
        observed=obs,
    )
    for k, v in vals.items():
        np.save(p / k, v)

    xenv = np.column_stack(
        [
            np.mean(np.array(raw), 1),
            x[:, :, 6:9].mean(1),
            env[["Latitude", "Longitude", "irr", "doy"]],
        ]
    )
    np.save(p / "xenv", norm(xenv, past))


def panel(tag, p, CACHE, tr, g):
    refs = np.unique(tr.geno_idx)
    src = "2k" if tag == "2k" else "400k"
    ids = pd.Index(np.load(CACHE / (src + "ids.npy")))
    pos = ids.get_indexer(g.geno_id)
    print("unmatched", sum(pos < 0))
    marks = pd.read_csv(CACHE / (src + "markers.csv"))
    z = np.memmap(
        CACHE / (src + ".bin"), mode="r", dtype="u1", shape=(len(marks), len(ids))
    )

    def get(ii):
        a = z[ii][:, pos].astype("f")
        a[:, pos < 0] = 255
        a[a > 2] = np.nan
        return a

    def chunks(n):
        return np.arange(0, n, 1024)

    qc = []
    trainrefs = refs[pos[refs] >= 0]
    for i in chunks(len(z)):
        a = get(slice(i, i + 1024))[:, trainrefs]
        f = np.nanmean(a, 1) * 0.5
        qc.extend(
            (np.minimum(f, 1 - f) >= 0.01)
            & (np.isfinite(a).mean(1) >= 0.95)
            & (np.nanstd(a, 1) > 0.0001)
        )
    idx = np.flatnonzero(qc)
    assert len(idx) > 500
    np.save(p / (tag + "_markers"), idx)
    if src == "2k":
        raw = get(slice(None)).T
        np.save(p / "raw", raw)
        b = raw[:, idx]
        np.save(
            p / "genotype_dosage", np.where(np.isfinite(b), b, np.nanmean(b[refs], 0))
        )
        np.save(p / "genotype_het", (b == 1).astype("f"))
    G = np.zeros((len(g), len(g)), "f")
    D = np.zeros_like(G)
    for i in chunks(len(idx)):
        b = get(idx[i : i + 1024]).T
        f = 0.5 * np.nanmean(b[refs], 0)
        m = np.nan_to_num(b - 2 * f)
        m /= m[refs].std(0).clip(0.0001)
        G += m @ m.T
        h = np.where(
            b == 0, -2 * f * f, np.where(b == 1, 2 * f * (1 - f), -2 * (1 - f) ** 2)
        )
        h[~np.isfinite(b)] = 0
        D += h @ h.T
    for k, K in [("G", G), ("D", D)]:
        K /= K.diagonal()[refs].mean()
        np.save(p / (tag + k), K)
    d = G.diagonal()
    dist = np.maximum(d[:, None] + d[None, :] - 2 * G, 0)
    i, j = np.random.default_rng(42).choice(refs, (2, 20000))
    scale = float(np.median(dist[i, j][dist[i, j] > 0]))
    rb = np.exp(-dist / (2 * scale))
    np.save(p / (tag + "R"), rb)
    if tag in ("2k", "HD"):
        from scipy.linalg import eigh

        K = (G + rb + D * 0.35).astype(float)
        k = K[:, refs]
        k = k - k[refs].mean(0) - k.mean(1)[:, None] + k[refs].mean()
        w, v = eigh(k[refs], subset_by_index=(len(refs) - 128, len(refs) - 1))
        spec = k @ (v / np.sqrt(w.clip(1e-6)))
        np.save(p / (tag + "spec"), norm(spec, refs))
    return pos < 0


def assign(x, unknown):
    from sklearn.model_selection import GroupKFold

    f = np.full(len(x), -1, int)
    rng = np.random.default_rng(seed)
    if unknown:
        import inspect

        # Pre-1.6 versions lack shuffle. Randomize group labels to break equal-size ties.
        ids, G = pd.factorize(x.geno_id, sort=True)
        if "shuffle" in inspect.signature(GroupKFold).parameters:
            splitter = GroupKFold(5, shuffle=True, random_state=seed)
        else:
            splitter = GroupKFold(5)
            ids = rng.permutation(len(G))[ids]
        for j, (_, ii) in enumerate(splitter.split(x, groups=ids)):
            f[ii] = j
    else:
        for i in x.groupby("env_id").indices.values():
            f[rng.permutation(i)] = np.arange(len(i)) % 5
    assert set(f) == set(range(5))
    return f


def prepare(path, cache, split_dir):
    """Read training observations and a separate, phenotype-free 2025 roster."""
    df = pd.read_csv(split_dir / "history.csv", dtype={"Hybrid": str})
    if not df.Year.between(2014, 2024).all():
        raise ValueError("history.csv must contain 2014–2024 only")
    roster = pd.read_csv(split_dir / "roster.csv", dtype={"Hybrid": str})
    if (
        set(roster) != set(["Year", "Env", "Hybrid", "Date_Planted"])
        or not roster.Year.eq(2025).all()
    ):
        raise ValueError("Invalid 2025 roster")
    df = pd.concat([df, roster], ignore_index=True)
    for k in ["Hybrid", "Env"]:
        df[k] = df[k].str.strip()
    df["doy"] = (
        pd.to_datetime(df.Date_Planted, format="%m/%d/%y", errors="coerce")
        .fillna(pd.to_datetime(df.Date_Planted, format="%m/%d/%Y", errors="coerce"))
        .dt.dayofyear
    )
    cols = "Yield_Mg_ha Pollen_DAP_days Silk_DAP_days Plant_Height_cm Ear_Height_cm Grain_Moisture".split()
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    traits = df.groupby(["Year", "Env", "Hybrid"])[cols].mean().reset_index()
    traits = traits[traits.Yield_Mg_ha.notna() | traits.Year.eq(2025)]
    assert len(traits) == 128790 and traits.Year.eq(2025).sum() == 10887
    traits.to_csv(cache / "traits.csv", index=False)
    env = traits.groupby("Env").Year.first().to_frame()
    env["doy"] = df.groupby("Env").doy.median()
    meta = pd.read_csv(next(path.glob("2_Training_Meta*.csv")), low_memory=False)
    for k in ["Latitude", "Longitude"]:
        v = (
            meta.filter(regex="^" + k + "_of_Field")
            .apply(pd.to_numeric, errors="coerce")
            .mean(axis=1)
        )
        meta[k] = v.fillna(
            pd.to_numeric(
                meta.filter(regex="^Weather_Station_" + k).iloc[:, 0], errors="coerce"
            )
        )
    meta["irr"] = (
        meta.Irrigated.astype(str)
        .str.lower()
        .str.strip()
        .str[0]
        .map({"y": 1.0, "n": 0.0})
    )
    env = env.join(meta.groupby("Env")[["Latitude", "Longitude", "irr"]].mean())
    env.to_csv(cache / "env.csv")
    daily = pd.read_csv(next(path.glob("*full_year.csv")))
    daily = daily[daily.Env.isin(env.index)].copy()
    daily["day"] = pd.to_datetime(daily.Date.astype(str), format="%Y%m%d").dt.dayofyear
    daily.drop(columns="Date").to_csv(cache / "weather.csv", index=False)
    for k in ("2k", "400k"):
        convert(k, path, cache)


def split(cache, fold):
    """Calendar year or known-environment fold 1..10."""
    y = 2024 if fold <= 10 else fold

    x = pd.read_csv(cache / "traits.csv", dtype={"Hybrid": str}).rename(
        columns=dict(
            Year="year", Env="env_id", Hybrid="geno_id", Yield_Mg_ha="yield_mgha"
        )
    )
    x = x[x.year <= y].copy().reset_index(drop=True)
    env = pd.read_csv(cache / "env.csv").rename(columns=dict(Year="year", Env="env_id"))
    env = env[env.year <= y].sort_values(["year", "env_id"]).reset_index(drop=True)
    env["site"] = env.env_id.str.rsplit("_", n=1).str[0]
    for k, lo, hi, default in [
        ("Latitude", 10, 60, 40),
        ("Longitude", -140, -50, -93),
        ("doy", 55, 250, 135),
        ("irr", 0, 1, 0.5),
    ]:
        v = env[k].where(env[k].between(lo, hi))
        hist = v[env.year < y]
        env[k] = (
            v.fillna(env.site.map(hist.groupby(env.site).median()))
            .fillna(hist.median())
            .fillna(default)
        )
    env["env_idx"] = np.arange(len(env))
    geno = pd.DataFrame(dict(geno_id=sorted(x.geno_id.unique())))
    geno["geno_idx"] = np.arange(len(geno))
    x = x.merge(geno, on="geno_id", how="left", validate="m:1").merge(
        env[["env_id", "env_idx"]], on="env_id", how="left", validate="m:1"
    )
    x = x.sort_values(KEY).reset_index(drop=True)
    assert x.env_idx.notna().all() and not x.duplicated(KEY).any()
    par = x.geno_id.str.extract(r"^\s*([^/]+?)\s*/\s*([^/]+?)\s*$")
    x["parent1"] = par[0]
    x["parent2"] = par[1]
    x["parent_conflict"] = False
    x["role_verified"] = False
    x["cv_group"] = np.where(
        x.geno_id.isin(x.loc[x.year < y, "geno_id"]), "CV0", "CV00"
    )

    if fold <= 10:
        pool = x[x.year >= 2018]
        idx = assign(pool, fold > 5)
        target = pool.iloc[idx == (fold - 1) % 5].copy()
        tr = x.drop(index=target.index)
        if fold > 5:
            tr = tr[~tr.geno_id.isin(target.geno_id)]
        assert set(target.env_idx) <= set(tr.env_idx)
    else:
        target = x[x.year == y].copy()
        tr = x[x.year < y]
        assert tr.year.max() < y
    target["cv_group"] = np.where(target.geno_id.isin(tr.geno_id), "CV0", "CV00")
    test = target[
        KEY
        + [
            "geno_idx",
            "env_idx",
            "parent1",
            "parent2",
            "parent_conflict",
            "role_verified",
            "cv_group",
        ]
    ]
    return tr.reset_index(drop=True), test.reset_index(drop=True), geno, env


def project(cache, out):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    tr, t, g, e = split(cache, 2025)
    x = pd.concat([tr[KEY], t[KEY]], ignore_index=True)
    x["site"] = x.env_id.str.rsplit("_", n=1).str[0]
    ids = np.load(cache / "400kids.npy")
    rows = []
    for y, b in x.groupby("year"):
        past = x[x.year < y]
        missing = ~b.geno_id.isin(ids)
        rows.append(
            dict(
                year=y,
                n_keys=len(b),
                pct_seen_hybrid=100 * b.geno_id.isin(past.geno_id).mean(),
                pct_seen_location=100 * b.site.isin(past.site).mean(),
                hd_missing_keys=missing.sum(),
                hd_missing_pct=100 * missing.mean(),
            )
        )
    pd.DataFrame(rows).to_csv(out / "g2f_yearly_profile.csv", index=False)

    def save(d, a, h, k):
        x = StandardScaler().fit(a[h]).transform(a)
        pca = PCA(2, svd_solver="full").fit(x[h])
        d[["pc1", "pc2"]] = pca.transform(x)
        d["pc1_var_ratio"], d["pc2_var_ratio"] = pca.explained_variance_ratio_
        d.to_csv(out / f"g2f_{k}_manifold_2d.csv", index=False)

    save(
        e[["year", "Latitude"]].rename(columns={"Latitude": "lat"}),
        np.load(cache / "2025/xenv.npy").astype(float),
        e.year.values < 2025,
        "env",
    )
    hit = g.geno_id.isin(ids).values
    first = x.groupby("geno_id").year.min().reindex(g.geno_id[hit]).values
    d = pd.DataFrame(
        dict(
            first_year=first, in_2025=g.geno_id[hit].isin(t.geno_id).astype(int).values
        )
    )
    save(d, np.load(cache / "2025/HDspec.npy")[hit].astype(float), first < 2025, "geno")
