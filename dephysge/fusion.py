import itertools

import numpy as np
from scipy.optimize import minimize

from .common import z
from .features import align

PRIOR = np.array([0.58, 0.18, 0.12, 0.12])
BOX = np.array([[0.45, 0.75], [0.1, 0.25], [0.1, 0.25], [0.05, 0.2]])
ATOMS = ["MK-GE", "SymAMMI", "DePhys-ODE", "DualRAG"]


def qp(Q, b, bd):
    # Solve every face of a bounded simplex. At most four variables.
    k = len(b)
    best = np.inf
    sol = None
    for face in itertools.product([-1, 0, 1], repeat=k):
        f = np.array(face)
        a = f != 0
        j = ~a
        v = np.zeros(k)
        v[a] = bd[a, (f[a] > 0).astype(int)]
        if j.any():
            m = Q[j][:, j]
            u = np.ones((j.sum(), 1))
            system = np.block([[m, u], [u.T, np.zeros((1, 1))]])
            rhs = np.r_[b[j] - Q[j][:, a] @ v[a], 1 - v.sum()]
            v[j] = np.linalg.lstsq(system, rhs, rcond=None)[0][:-1]
        if (
            abs(v.sum() - 1) > 1e-9
            or (v < bd[:, 0] - 1e-9).any()
            or (v > bd[:, 1] + 1e-9).any()
        ):
            continue
        loss = v @ Q @ v - 2 * b @ v
        if loss < best:
            best = loss
            sol = v.copy()
    assert sol is not None
    return sol


def moments(X, y, groups):
    return tuple(
        np.mean(a, axis=0)
        for a in zip(
            *[(X[i].T @ X[i] / len(i), X[i].T @ y[i] / len(i)) for i in groups]
        )
    )


def shrink(history, omit=-1):
    active = np.arange(4) != omit
    p = PRIOR[active].copy()
    bounds = BOX[active].copy()
    if omit == 0:
        bounds = np.minimum(1, bounds / p.sum())
    p /= p.sum()
    w = np.zeros(4)
    solution = p.copy()
    if history:
        Q, b = [np.mean(a, axis=0) for a in zip(*history)]
        Q = Q[active][:, active]
        b = b[active]
        if omit < 0:
            fit = minimize(
                lambda x: x @ Q @ x - 2 * b @ x,
                p,
                jac=lambda x: 2 * (Q @ x - b),
                method="SLSQP",
                bounds=bounds,
                constraints={"type": "eq", "fun": lambda x: x.sum() - 1},
                options={"ftol": 1e-11, "maxiter": 300},
            )
            if not fit.success:
                raise ArithmeticError(fit.message)
            solution = fit.x
        else:
            solution = qp(Q, b, bounds)
    alpha = len(history) / (len(history) + 6)
    w[active] = (1 - alpha) * p + alpha * solution
    assert abs(w.sum() - 1) < 1e-7
    return w, solution


def assemble(t, raw, miss, off, history, known):
    # Only one alignment, after averaging normalized seed-level predictions.
    values = {
        n: raw[n]
        for n in (
            "GBLUP",
            "GBLUP-G×E",
            "RKHS-G×E",
            "BayesB",
            "LightGBM",
            "CatBoost",
            "TabM",
            "MegaSEM",
            "mm + ZSEMF",
        )
    }
    values["MK-GE (Raw)"] = raw["MK-GE"]
    for k in ATOMS + (
        []
        if known
        else ["CoupledPhys-ODE", "SymAMMI-LinMain", "DePhys-ODE (Weather Shuffle)"]
    ):
        values[k] = align(raw[k], t, miss, off)
    X = np.column_stack([values[k] for k in ATOMS])
    if known:
        values["DePhysGE"] = z(X @ PRIOR, t)
        return values, {}, {}
    X = np.column_stack([z(a, t) for a in X.T])
    U = np.column_stack([z(raw[k], t) for k in ATOMS])
    mats = {"main": X, "raw": U, "coupled": X.copy(), "dual": X.copy()}
    mats["coupled"][:, 2] = z(values["CoupledPhys-ODE"], t)
    mats["dual"][:, 1] = z(values["SymAMMI-LinMain"], t)
    weights = {}
    for case, name in zip(
        mats,
        [
            "DePhysGE",
            "DePhysGE w/o Imputation (Reweight)",
            "DePhysGE-CoupledPhys",
            "DePhysGE-DualLinMain",
        ],
    ):
        w, q = shrink(history[case])
        values[name] = z(mats[case] @ w, t)
        weights[name] = dict(weight=w.tolist(), qp=q.tolist())
    w = np.asarray(weights["DePhysGE"]["weight"])
    values["DePhysGE w/o Imputation (FrozenW)"] = z(U @ w, t)
    values["DePhysGE (Fixed Prior)"] = z(X @ PRIOR, t)
    values["DePhysGE-NoRAG (Static)"] = z(X[:, :3] @ np.array([0.62, 0.23, 0.15]), t)
    sh = X.copy()
    sh[:, 2] = z(values["DePhys-ODE (Weather Shuffle)"], t)
    values["DePhysGE (Weather Shuffle)"] = z(sh @ w, t)
    for j, k in enumerate(ATOMS):
        omit = "DePhysGE w/o " + k
        w, _ = shrink(history["main"], j)
        fixed, _ = shrink([], j)
        values[omit] = z(X @ w, t)
        values[omit + " (Prior)"] = z(X @ fixed, t)
    return values, mats, weights


def observe(history, mats, t, target):
    assert t.year.max() < 2025
    groups = list(t.groupby("env_id").indices.values())
    for name, X in mats.items():
        history[name].append(moments(X, z(target, t), groups))
