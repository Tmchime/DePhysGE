import inspect

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .common import norm, z


def retrieve(tr, t, y, s, arr, anchors, checkpoint, known):
    import torch

    torch.manual_seed(s)
    torch.set_num_threads(1)
    from tabpfn import TabPFNRegressor

    assert torch.cuda.is_available()
    spec = arr(y, "HDspec")
    q = arr(y, "xenv")
    cl = q / np.linalg.norm(q, axis=1, keepdims=True).clip(0.001)
    data = pd.concat(
        [tr[["env_idx", "geno_idx"]], t[["env_idx", "geno_idx"]]], ignore_index=True
    )
    gi, ei = data.geno_idx.values, data.env_idx.values
    assert (
        np.isfinite(anchors[data.index >= len(tr)]).all()
        and np.isfinite(anchors[: len(tr)][tr.year.values >= 2016]).all()
    )
    ref = np.flatnonzero(tr.year.values >= 2016)
    X = norm(np.column_stack([anchors, spec[gi, :24], q[ei, :18]]), ref)
    target = z(tr.yield_mgha, tr)
    keys = np.unique(ei[ref])
    groups = {j: ref[ei[ref] == j] for j in keys}
    means = np.stack([spec[gi[groups[j]]].mean(0) for j in keys])
    options = dict(
        model_path=checkpoint,
        device="cuda",
        random_state=s,
        n_estimators=4,
        allow_auto_download=False,
        ignore_pretraining_limits=True,
    )
    args = inspect.signature(TabPFNRegressor).parameters
    if "model_path" not in args:
        raise RuntimeError("Local TabPFN v2 checkpoint required")
    model = TabPFNRegressor(**{k: v for k, v in options.items() if k in args})
    scores = []
    for view in range(3):
        pred = np.full(len(t), np.nan)
        for j, jj in t.groupby("env_idx").indices.items():
            rng = np.random.default_rng(s + j)
            sim = cl[keys] @ cl[j]
            gsim = -np.linalg.norm(means - spec[t.geno_idx.values[jj]].mean(0), axis=1)
            zz = lambda x: (x - x.mean()) / max(x.std(), 1e-5)
            score = [sim, gsim, zz(sim) + zz(gsim)][view]
            if not known:
                rng.random(len(sim))
            keep = keys[np.argsort(-score)[:15]]
            ix = np.concatenate([groups[m] for m in keep])
            ii = rng.choice(ix, min(len(ix), 8000), replace=False)
            assert ii.max() < len(tr)
            model.fit(X[ii], target[ii])
            pred[jj] = model.predict(X[len(tr) + jj])
        scores.append(z(pred, t))
    return z(np.mean(scores, axis=0), t), scores[2]


def crossfit(tr, t, fold, predict):
    # Known environments need two inner OOF fits for the retrieval library.
    groups = tr.groupby("env_id").indices
    idx = np.zeros(len(tr), int)
    if fold > 5:
        for j, (_, b) in enumerate(GroupKFold(2).split(tr, groups=tr.geno_id)):
            idx[b] = j
    else:
        rng = np.random.default_rng(20261214)
        for rows in groups.values():
            idx[rng.permutation(rows)] = np.arange(len(rows)) % 2
    bank = np.full((len(tr), 3), np.nan)
    for j in (0, 1):
        a = tr[idx != j].reset_index(drop=True)
        b = tr[idx == j][t.columns].reset_index(drop=True)
        if fold > 5:
            assert not b.geno_id.isin(a.geno_id).any()
        bank[idx == j] = predict(a, b)
    return bank
