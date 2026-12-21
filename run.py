"""Single public entry point. No scheduler or remote services required."""

import argparse
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def safe(p):
    resolved = p.resolve()
    if TASK_ROOT not in resolved.parents:
        raise ValueError(f"Path outside project: {p}")
    return resolved


def directory(p):
    target = safe(p)
    target.mkdir(exist_ok=True)
    return target


@contextmanager
def output_directory(target, command, overwrite):
    """Replace only a previous output of this command, after success."""
    target = safe(target)
    marker = ".dephysge"
    if not target.exists():
        target.mkdir()
        (target / marker).write_text(command, encoding="ascii")
        yield target
        return
    if not overwrite:
        raise FileExistsError(f"{target} exists. Use --overwrite or a new --run name.")
    owner = safe(target / marker)
    if not owner.is_file() or owner.read_text(encoding="ascii") != command:
        raise ValueError(f"Not a {command} output directory: {target}")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".dephysge-") as tmp:
        stage = directory(Path(tmp) / "new")
        (stage / marker).write_text(command, encoding="ascii")
        yield stage
        previous = safe(Path(tmp) / "previous")
        target.rename(previous)
        try:
            stage.rename(target)
        except OSError:
            previous.rename(target)
            raise


def replay(run, figures):
    import shutil

    import pandas as pd

    from dephysge.evaluation import mechanisms, table

    ref = safe(TASK_ROOT / "reference")
    for p in ref.glob("*.csv"):
        shutil.copyfile(safe(p), run / p.name)
    read = lambda n: pd.read_csv(run / (n + ".csv"))
    tab, ci = table(read("environment_rolling"), read("environment_known"), run)
    mechanisms(read("mechanisms"), run)
    if figures:
        from dephysge.graphics import render

        render(run)
    print(
        tab[["model", "2018-2024_r", "2025_r", "2018-2025_r"]].to_string(
            index=False, float_format="{:.4f}".format
        )
    )
    print("Paired contrasts:", len(ci))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    c = p.add_subparsers(dest="cmd", required=True)
    for key in ["replay", "train", "score", "isolate", "test"]:
        a = c.add_parser(key)
        if key != "test":
            a.add_argument("--run", default=key, help="Output name under runs/")
            a.add_argument(
                "--overwrite",
                action="store_true",
                help="Replace this command's existing output after success",
            )
        if key in ["score", "replay"]:
            a.add_argument("--figures", action="store_true")
        if key == "train":
            for k in ["data", "checkpoint", "split-dir"]:
                a.add_argument("--" + k, type=Path, required=True)
        if key == "score":
            a.add_argument("--labels", type=Path, required=True)
        if key == "isolate":
            a.add_argument("--traits", type=Path, required=True)
    args = p.parse_args()
    tmp = directory(TASK_ROOT / ".cache")
    for env in [
        "TEMP",
        "TMP",
        "TMPDIR",
        "MPLCONFIGDIR",
        "XDG_CACHE_HOME",
        "TORCH_HOME",
        "HF_HOME",
        "NUMBA_CACHE_DIR",
        "TABPFN_MODEL_CACHE_DIR",
    ]:
        os.environ[env] = str(tmp)
    for env in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[env] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    if args.cmd in ("train", "test", "score") and sys.platform == "win32":
        import importlib.util

        if importlib.util.find_spec("torch"):
            __import__("torch")
    if args.cmd == "test":
        import unittest

        suite = unittest.defaultTestLoader.discover(str(TASK_ROOT / "tests"))
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
        return
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run):
        p.error("Invalid run name")
    runs = directory(TASK_ROOT / "runs")
    run = safe(runs / args.run)
    if run.parent != runs:
        p.error("Run must be a direct child of runs/")
    target = safe(run / "evaluation") if args.cmd == "score" else run
    if args.cmd == "score" and (target.parent != run or not run.is_dir()):
        p.error("Select an existing training run")
    try:
        with output_directory(target, args.cmd, args.overwrite) as out:
            if args.cmd == "score":
                from dephysge.external import score_predictions

                score_predictions(run, args.labels, args.figures, out=out)
            elif args.cmd == "isolate":
                from dephysge.external import isolate

                isolate(out, args.traits)
            elif args.cmd == "replay":
                replay(out, args.figures)
            else:
                from dephysge.experiment import train

                train(
                    args.data.resolve(),
                    args.checkpoint.resolve(),
                    out,
                    args.split_dir.resolve(),
                )
    except FileExistsError as exc:
        p.error(str(exc))
    print(target)


if __name__ == "__main__":
    main()
