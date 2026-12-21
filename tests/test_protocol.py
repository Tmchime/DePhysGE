"""Protocol tests do not open study labels or require network access."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from dephysge.external import isolate, score_predictions

TASK_ROOT = Path(__file__).resolve().parents[1]


class Protocol(unittest.TestCase):
    def test_held_out_year(self):
        with tempfile.TemporaryDirectory(dir=TASK_ROOT / ".cache") as name:
            d = Path(name)
            x = pd.DataFrame(
                {
                    "Year": range(2014, 2026),
                    "Env": "site",
                    "Hybrid": "A/B",
                    "Date_Planted": "05/01/21",
                }
            )
            for k in "Yield_Mg_ha Pollen_DAP_days Silk_DAP_days Plant_Height_cm Ear_Height_cm Grain_Moisture".split():
                x[k] = list(range(11)) + [99999]
            src = d / "sample.csv"
            x.to_csv(src, index=False)
            isolate(d, src)
            a = pd.read_csv(d / "history.csv")
            r = pd.read_csv(d / "roster.csv")
            self.assertTrue(a.Year.max() == 2024 and len(a) == 11)
            self.assertEqual(list(r.columns), ["Year", "Env", "Hybrid", "Date_Planted"])
            self.assertEqual(
                pd.read_csv(d / "private_labels.csv").Yield_Mg_ha.item(), 99999
            )

    def test_modified_predictions(self):
        with tempfile.TemporaryDirectory(dir=TASK_ROOT / ".cache") as name:
            d = Path(name)
            files = [
                "2025.csv",
                "historical.csv",
                "weights.json",
                "G+E+_metrics.csv",
                "G-E+_metrics.csv",
            ]
            h = {}
            for file in files:
                (d / file).write_bytes(b"test")
                h[file] = hashlib.sha256(b"test").hexdigest()
            (d / "predictions.json").write_text(json.dumps({"hashes": h}))
            (d / "weights.json").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                score_predictions(d, d / "does-not-exist")
            self.assertFalse((d / "evaluation").exists())

    def test_model_registry(self):
        x = pd.read_csv(TASK_ROOT / "reference" / "table_s1.csv")
        self.assertEqual(len(x), 31)
        self.assertTrue(x.model.is_unique)
        self.assertTrue(x[["r_2018_2024", "r_2025"]].abs().le(1).all().all())
        self.assertEqual(x.category.eq("External baseline").sum(), 9)
        for p in (TASK_ROOT / "reference").glob("*.csv"):
            fields = pd.read_csv(p, nrows=0).columns
            self.assertFalse(
                {
                    "Hybrid",
                    "hybrid_id",
                    "Yield_Mg_ha",
                    "Pollen_DAP_days",
                    "Silk_DAP_days",
                    "geno_id",
                }
                & set(fields)
            )

    def test_overwrite(self):
        from run import output_directory, safe

        with tempfile.TemporaryDirectory(dir=TASK_ROOT / ".cache") as name:
            target = Path(name) / "evaluation"
            with output_directory(target, "score", False) as out:
                (out / "result").write_text("old")
            with (
                self.assertRaises(FileExistsError),
                output_directory(target, "score", False),
            ):
                pass
            with self.assertRaises(ValueError), output_directory(target, "train", True):
                pass
            with (
                self.assertRaises(RuntimeError),
                output_directory(target, "score", True),
            ):
                raise RuntimeError("Interrupted evaluation")
            self.assertEqual((target / "result").read_text(), "old")
            with output_directory(target, "score", True) as out:
                (out / "result").write_text("new")
            self.assertEqual((target / "result").read_text(), "new")
            with self.assertRaises(ValueError):
                safe(TASK_ROOT / ".." / "outside")

    def test_calibration_labels(self):
        from dephysge.evaluation import mechanisms

        data = pd.read_csv(TASK_ROOT / "reference" / "mechanisms.csv")
        with tempfile.TemporaryDirectory(dir=TASK_ROOT / ".cache") as name:
            out = Path(name)
            ci = mechanisms(data, out)
            self.assertEqual(len(ci), 1188)
            self.assertEqual(len(pd.read_csv(out / "weather_shuffle.csv")), 18)
            cal = pd.read_csv(out / "calibration.csv")
            self.assertEqual(
                set(cal.model), {"Single-Baseline", "OOF-Adaptive", "Dual-Baseline"}
            )
            self.assertTrue(cal.groupby("model").size().eq(9).all())
            summary = cal[cal.model.eq("Dual-Baseline")].set_index("period")
            self.assertAlmostEqual(summary.loc["2018-2024", "rmse"], 2.6007, places=4)
            self.assertAlmostEqual(summary.loc["2025", "bias"], -0.0144, places=4)
