"""Tests use artificial rows or published aggregate statistics only."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dephysge.common import z
from dephysge.evaluation import paired, table
from dephysge.external import score_predictions

TASK_ROOT = Path(__file__).resolve().parents[1]


def tmp():
    return tempfile.TemporaryDirectory(dir=TASK_ROOT / ".cache")


class Reference(unittest.TestCase):
    def test_table(self):
        load = lambda f: pd.read_csv(TASK_ROOT / "reference" / f)
        with tmp() as d:
            m, c = table(
                load("environment_rolling.csv"), load("environment_known.csv"), Path(d)
            )
            self.assertEqual((len(m), len(c)), (10, 72))
            a = m.set_index("model").loc["DePhysGE"]
            self.assertAlmostEqual(a["2018-2024_r"], 0.319261, places=6)
            self.assertAlmostEqual(a["2025_r"], 0.492003, places=6)
            self.assertEqual(
                c[
                    (c.right == "RKHS-G×E") & (c.metric == "r") & (c.period == "2025")
                ].wins.item(),
                18,
            )

    def test_constant(self):
        t = pd.DataFrame({"env_id": ["a", "a", "b", "b"]})
        self.assertTrue(np.allclose(z([1, 1, 2, 2], t), 0))

    def test_missing_stratum(self):
        t = pd.DataFrame(
            dict(year=[2025] * 2, env=["a", "a"], model=["x", "y"], cv1=[np.nan] * 2)
        )
        res = paired(t, "cv1", "x", "y")
        self.assertTrue(np.isnan(res["delta"]))
        self.assertEqual(res["draws"], 0)

    def test_missing_predictions(self):
        with tmp() as d:
            with self.assertRaises(FileNotFoundError):
                score_predictions(Path(d), Path(d) / "never-open")
            self.assertFalse((Path(d) / "evaluation").exists())


class Synthetic(unittest.TestCase):
    def setUp(self):
        import importlib.util

        if not importlib.util.find_spec("torch") or not importlib.util.find_spec(
            "sklearn"
        ):
            self.skipTest("Requires training extras")

    def test_splits(self):
        from dephysge.data import split

        with tmp() as dest:
            dest = Path(dest)
            x = pd.DataFrame(
                [
                    (y, f"A_{y}", f"X{i}/Y", float(i))
                    for y in range(2014, 2026)
                    for i in range(40)
                ],
                columns=["Year", "Env", "Hybrid", "Yield_Mg_ha"],
            )
            x.to_csv(dest / "traits.csv", index=False)
            x[["Year", "Env"]].drop_duplicates().assign(
                Latitude=40.0, Longitude=-90.0, doy=120.0, irr=0.0
            ).to_csv(dest / "env.csv", index=False)
            for fold in [*range(1, 11), 2018, 2025]:
                a, b, _, _ = split(dest, fold)
                self.assertNotIn("yield_mgha", b)
                if fold > 10:
                    self.assertLess(a.year.max(), b.year.min())
                else:
                    self.assertTrue(set(b.env_id) <= set(a.env_id))
                    if fold > 5:
                        self.assertFalse(b.geno_id.isin(a.geno_id).any())

    def test_weights(self):
        from dephysge.fusion import PRIOR, shrink

        for omit in range(-1, 4):
            w, _ = shrink([], omit)
            if omit < 0:
                np.testing.assert_allclose(w, PRIOR)
            else:
                self.assertEqual(w[omit], 0.0)
            w, q = shrink([(np.eye(4), np.array([0.3, 0.2, 0.1, 0.1]))] * 7, omit)
            self.assertAlmostEqual(sum(w), 1.0)
            self.assertTrue(np.all(w >= 0))

    def test_networks(self):
        import torch

        from dephysge import networks as models
        from dephysge.tabm import tabm

        torch.set_num_threads(1)
        rng = np.random.default_rng(4)
        e = pd.DataFrame({"year": np.repeat(np.arange(2014, 2019), 2)})
        n = 32
        allrows = pd.DataFrame(
            dict(
                env_idx=np.repeat(np.arange(10), n), geno_idx=np.tile(np.arange(n), 10)
            )
        )
        allrows["year"] = e.year.values[allrows.env_idx]
        allrows["env_id"] = "trial" + allrows.env_idx.astype(str)
        tr = allrows[allrows.year < 2018].copy()
        t = allrows[allrows.year == 2018].reset_index(drop=True)
        tr["yield_mgha"] = rng.normal(10, 2, len(tr))
        for k, c in zip(models.AUX, [66, 69, 140, 60, 12]):
            tr[k] = rng.normal(c, 2, len(tr))

        def gen(*shape):
            return rng.normal(size=shape).astype("f")

        p = gen(n, 2, 33)
        p[:, :, -1] = 1.0
        d = dict(
            X=gen(n, 129),
            P=p,
            E=gen(10, 60),
            freq=gen(len(allrows), 2),
            matched=np.ones(n, bool),
            hist=np.arange(2014, 2018),
        )
        arrays = dict(
            weather=np.abs(gen(10, 140, 15)) * 5,
            daily_day=np.tile(np.arange(140), (10, 1)),
            observed=np.ones((10, 140, 11), bool),
            HDspec=gen(n, 128),
            fixed_stage_weather=gen(10, 4, 15, 4),
        )
        arr = lambda y, k: arrays[k]
        for fn in (
            models.physical,
            models.symmetric,
            models.coupled,
            models.linear_sym,
        ):
            out = fn(2018, 42, (tr, t, None, e, d), arr)
            self.assertEqual(out["raw"].shape, (len(t),))
            self.assertTrue(np.isfinite(out["raw"]).all())
        self.assertTrue(np.isfinite(tabm(tr, t, e, 2018, 42, arr, "cpu")).all())

    def test_kernels(self):
        from dephysge import data, kernels

        rng = np.random.default_rng(41)
        with tmp() as path:
            path = Path(path)
            n = 142
            ids = np.array([f"P{k}/Q" for k in range(n)])
            np.save(path / "400kids.npy", ids)
            pd.DataFrame({"chr": 1, "pos": np.arange(600)}).to_csv(
                path / "400kmarkers.csv", index=False
            )
            rng.integers(0, 3, (600, n), dtype="u1").tofile(path / "400k.bin")
            g = pd.DataFrame(dict(geno_idx=np.arange(n), geno_id=ids))
            e = pd.DataFrame(
                dict(
                    year=[2014, 2015, 2016, 2017, 2018],
                    Latitude=np.arange(5) + 40,
                    Longitude=-90,
                    doy=120,
                    irr=0,
                )
            )
            weather = pd.DataFrame(
                dict(
                    Env=np.repeat(np.arange(5), 140),
                    day=np.tile(np.arange(120, 260), 5),
                )
            )
            e["env_id"] = np.arange(5)
            from dephysge.weather import RAW

            for col in [
                *RAW.values(),
                "GWETTOP",
                "GWETROOT",
                "GWETPROF",
                "ALLSKY_SFC_PAR_TOT",
                "ALLSKY_SFC_SW_DNI",
            ]:
                weather[col] = rng.uniform(10, 20, len(weather))
            weather["T2M_MAX"] += 10
            weather.to_csv(path / "weather.csv", index=False)
            data.weather(2018, e, path, path)
            a = pd.DataFrame(
                dict(
                    env_idx=np.repeat(np.arange(5), n), geno_idx=np.tile(g.geno_idx, 5)
                )
            )
            a["env_id"] = a.env_idx
            a["geno_id"] = ids[a.geno_idx]
            a["parent1"] = a.geno_id.str.split("/").str[0]
            a["parent2"] = "Q"
            a["parent_conflict"] = False
            a["role_verified"] = False
            tr = a[a.env_idx < 4].copy()
            t = a[a.env_idx == 4].reset_index(drop=True)
            tr["yield_mgha"] = rng.normal(size=len(tr)) + np.tile(rng.normal(size=n), 4)
            missing = data.panel("HD", path, path, tr, g)
            arr = lambda y, k: np.load(path / (k + ".npy"))
            self.assertEqual(arr(2018, "HDspec").shape, (n, 128))
            self.assertEqual(arr(2018, "xenv").shape, (5, 22))
            for kind in [
                "GBLUP",
                "GBLUP-G×E",
                "main_anchor",
                "interaction_anchor",
                "MK-GE",
            ]:
                v, _ = kernels.predict(tr, t, g, e, kind, 42, 2018, arr, missing)
                self.assertTrue(np.isfinite(v).all())
            self.assertTrue(
                np.isfinite(kernels.rk(tr, t, e, 2018, 42, arr, missing, {})).all()
            )

    def test_alignment_and_variants(self):
        from dephysge.evaluation import MODELS
        from dephysge.features import align
        from dephysge.fusion import ATOMS, assemble

        t = pd.DataFrame(
            dict(env_id=np.repeat(["a", "b"], 20), env_idx=np.repeat([0, 1], 20))
        )
        rng = np.random.default_rng(5)
        names = (
            MODELS[:-1]
            + ATOMS
            + ["CoupledPhys-ODE", "SymAMMI-LinMain", "DePhys-ODE (Weather Shuffle)"]
        )
        raw = {k: rng.normal(size=len(t)) for k in names}
        missing = np.arange(len(t)) % 10 == 0
        off = rng.normal(size=len(t))
        vals, _, _ = assemble(
            t,
            raw,
            missing,
            off,
            {k: [] for k in ("main", "raw", "coupled", "dual")},
            False,
        )
        for name in ATOMS:
            np.testing.assert_array_equal(vals[name], align(raw[name], t, missing, off))
        expected = set(pd.read_csv(TASK_ROOT / "reference/table_s1.csv").model)
        self.assertEqual(
            set(vals) - {"DePhysGE (Weather Shuffle)", "DePhys-ODE (Weather Shuffle)"},
            expected,
        )
