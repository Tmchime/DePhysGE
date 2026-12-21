import json

import numpy as np
import pandas as pd

from .evaluation import MODELS, score, table


def isolate(run, traits):
    data = pd.read_csv(traits, dtype=str, keep_default_na=False)
    year = data.Year.str.strip().astype(int)
    assert set(year) == set(range(2014, 2026))
    keys = ["Year", "Env", "Hybrid"]
    data.loc[
        year < 2025,
        keys
        + [
            "Date_Planted",
            "Yield_Mg_ha",
            "Pollen_DAP_days",
            "Silk_DAP_days",
            "Plant_Height_cm",
            "Ear_Height_cm",
            "Grain_Moisture",
        ],
    ].to_csv(run / "history.csv", index=False)
    data.loc[year == 2025, keys + ["Date_Planted"]].to_csv(
        run / "roster.csv", index=False
    )
    data.loc[year == 2025, keys + ["Yield_Mg_ha"]].to_csv(
        run / "private_labels.csv", index=False
    )


def score_predictions(run, labels, figures=False, *, out=None):
    import hashlib

    def sha(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    manifest = run / "predictions.json"
    if manifest.resolve().parent != run.resolve():
        raise ValueError(manifest)
    files = json.loads(manifest.read_text("utf8"))["hashes"]
    required = {
        "2025.csv",
        "historical.csv",
        "weights.json",
        "G+E+_metrics.csv",
        "G-E+_metrics.csv",
    }
    if not required <= files.keys():
        raise ValueError("Incomplete prediction files")
    for name, expected in files.items():
        p = run / name
        if p.parent != run or p.resolve().parent != run.resolve() or sha(p) != expected:
            raise ValueError(name)
    frame = pd.read_csv(run / "2025.csv", dtype={"geno_id": str})
    keys = ["year", "env_id", "geno_id"]
    assert (
        frame.year.eq(2025).all()
        and not frame.duplicated(keys).any()
        and len(frame) == 10887
    )
    names = [k[4:] for k in frame.columns if k.startswith("abs_")]
    assert set(MODELS) <= set(names) and np.isfinite(frame.iloc[:, 4:].values).all()
    if out is None:
        out = run / "evaluation"
        out.mkdir()
    b = pd.read_csv(
        labels,
        usecols=["Year", "Env", "Hybrid", "Yield_Mg_ha"],
        dtype=str,
        keep_default_na=False,
    )
    assert b.Year.str.strip().eq("2025").all()
    b["obs"] = pd.to_numeric(b.Yield_Mg_ha, errors="coerce")
    b["year"] = 2025
    b["env_id"] = b.Env.str.strip()
    b["geno_id"] = b.Hybrid.str.strip()
    a = frame.merge(b.groupby(keys, as_index=False).obs.mean(), on=keys, validate="1:1")
    assert len(a) == 10887
    a = a[np.isfinite(a.obs)]
    assert len(a) == 10694 and a.env_id.nunique() == 24
    scores = score(
        2025,
        a.env_id.values,
        a.cv_group.eq("CV0").values,
        a.obs.values,
        {k: (a[k].values, a["abs_" + k].values) for k in names},
    )
    scores.to_csv(out / "2025_metrics.csv", index=False)
    allscores = pd.concat(
        [pd.read_csv(run / "historical.csv"), scores], ignore_index=True
    )
    h = allscores[allscores.model.isin(MODELS)]
    cv = pd.concat([pd.read_csv(run / (n + "_metrics.csv")) for n in ["G+E+", "G-E+"]])
    cv = cv[cv.model.isin(MODELS)].rename(
        columns={"rmse": "RMSE", "bias": "Bias", "top10": "Top10"}
    )
    table(h, cv, out)
    from .evaluation import mechanisms

    names = {
        "DePhysGE",
        "DePhysGE (Fixed Prior)",
        "DePhys-ODE",
        "DePhys-ODE (Weather Shuffle)",
        "DePhysGE (Weather Shuffle)",
        "Single-Baseline",
        "OOF-Adaptive",
    }
    subset = allscores.model.isin(names) | allscores.model.str.startswith(
        "DePhysGE w/o "
    )
    mechanisms(allscores.loc[subset], out)
    h.to_csv(out / "environment_rolling.csv", index=False)
    cv.to_csv(out / "environment_known.csv", index=False)
    import shutil

    for name in (
        "annual_weights",
        "correlation_change",
        "g2f_yearly_profile",
        "g2f_geno_manifold_2d",
        "g2f_env_manifold_2d",
    ):
        shutil.copyfile(run / (name + ".csv"), out / (name + ".csv"))
    allscores.groupby(["model", "year"]).mean(numeric_only=True).to_csv(
        out / "all_annual.csv"
    )
    if figures:
        from .graphics import render

        render(out)
