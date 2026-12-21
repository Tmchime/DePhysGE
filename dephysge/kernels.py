from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist, pdist

from .common import norm, z


@dataclass
class Kernel:
    name: str
    block: np.ndarray  # all genotype rows x training genotype columns


class ProfiledREML:
    def __init__(self, blocks, transform, reduced_y, sum_squares, residual_dof, refs):
        self.blocks = blocks
        self.T = transform
        self.y = reduced_y
        self.complement = max(0.0, sum_squares - float(reduced_y @ reduced_y))
        self.n = transform.shape[1]
        self.extra_df = residual_dof - self.n
        if self.extra_df < 0 or self.n == 0:
            raise ValueError("Invalid restricted likelihood dimension")
        self.eye = np.eye(self.n)
        self.cov = []
        for K in blocks:
            p = transform.T @ (K[refs] @ transform)
            self.cov.append(np.ascontiguousarray((p + p.T) / 2))

    def matrix(self, variances):
        a = np.eye(self.n) * variances[0]
        for var, k in zip(variances[1:], self.cov):
            a += var * k
        return a

    def loss(self, log_vars):
        v = np.exp(log_vars)
        a = self.matrix(v)
        L = cho_factor(a, lower=True, check_finite=False, overwrite_a=True)
        u = cho_solve(L, self.y, check_finite=False)
        inverse = cho_solve(L, self.eye, check_finite=False)
        np.subtract(inverse, np.outer(u, u), out=inverse)
        val = 0.5 * (
            2 * np.log(L[0].diagonal()).sum()
            + self.extra_df * log_vars[0]
            + self.y @ u
            + self.complement / v[0]
        )
        grad = np.array(
            [
                np.trace(inverse) + self.extra_df / v[0] - self.complement / v[0] ** 2,
                *[np.einsum("ij,ij->", inverse, k) for k in self.cov],
            ]
        ) * (0.5 * v)
        return float(val), grad

    def fit(self):
        dimension = len(self.cov)
        bounds = [(np.log(1e-8), np.log(1e2))] * (dimension + 1)
        fits = []
        for residual in (0.50, 0.25, 0.75):
            x0 = np.log([residual, *([(1 - residual) / dimension] * dimension)])
            result = minimize(
                self.loss,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 80, "ftol": 1e-8, "gtol": 1e-4},
            )
            fits.append(result)
        valid = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
        if not valid:
            raise RuntimeError(
                f"Multikernel REML did not converge: {[str(f.message) for f in fits]}"
            )
        selected = min(valid, key=lambda fit: fit.fun)
        v = np.exp(selected.x)
        L = cho_factor(self.matrix(v), lower=True, check_finite=False)
        alpha = self.T @ cho_solve(L, self.y, check_finite=False)
        output = sum(var * (K @ alpha) for var, K in zip(v[1:], self.blocks))
        return (
            output,
            v,
            [
                {
                    "success": bool(f.success),
                    "objective": float(f.fun),
                    "iterations": int(f.nit),
                    "message": str(f.message),
                }
                for f in fits
            ],
        )


def parent_kernels(frame, references):
    role = frame.role_verified.to_numpy(dtype=bool)
    conflict = frame.parent_conflict.to_numpy(dtype=bool)
    first = np.where(conflict, "", frame.parent1.fillna("").to_numpy(dtype=str))
    second = np.where(conflict, "", frame.parent2.fillna("").to_numpy(dtype=str))
    if any("\x1f" in name for name in [*first, *second]):
        raise ValueError("Reserved separator in parent data")

    def shared(a, b):
        return (a[:, None] != "") & (b[None, :] != "") & (a[:, None] == b[None, :])

    def role_kernel(labels):
        label = np.where(role, labels, "")
        return shared(label, label[references]).astype(np.float32)

    blocks = []
    if role[references].any():
        f, m = role_kernel(first), role_kernel(second)
        blocks.extend([Kernel("GCA_F", f), Kernel("GCA_M", m), Kernel("SCA_FM", f * m)])
    # With unverified cross directions use a shared additive parent incidence
    # and an unordered cross identity. Do not impute sex or tester direction.
    if (~role[references]).any():
        left = np.where(role, "", first)
        right = np.where(role, "", second)
        if np.any(left == right):
            right = np.where(left == right, "", right)
        ln = (left != "").astype(np.float32) + (right != "").astype(np.float32)
        shared_parent = shared(left, left[references]).astype(np.float32)
        shared_parent += shared(left, right[references])
        shared_parent += shared(right, left[references])
        shared_parent += shared(right, right[references])
        shared_parent /= np.sqrt(np.maximum(ln[:, None] * ln[None, references], 1.0))
        unordered_pair = np.array(
            [
                "\x1f".join(sorted([a, b])) if a and b else ""
                for a, b in zip(left, right)
            ]
        )
        blocks.extend(
            [
                Kernel("GCA_U", shared_parent),
                Kernel(
                    "SCA_U",
                    shared(unordered_pair, unordered_pair[references]).astype(
                        np.float32
                    ),
                ),
            ]
        )
    return blocks


def normalized_blocks(kernels, refs):
    blocks, names, skipped = [], [], []
    for kernel in kernels:
        k = kernel.block
        diag = k[refs, np.arange(len(refs))]
        scale = float(diag.mean(dtype=np.float64))
        if scale > 1e-12 and np.isfinite(scale):
            blocks.append(k / scale)
            names.append(kernel.name)
        else:
            skipped.append(kernel.name)
    return blocks, names, skipped


def hydrate_parents(train, target, index):
    columns = ["geno_id", "parent1", "parent2", "parent_conflict", "role_verified"]
    parent = pd.concat(
        [train[columns], target[columns]], ignore_index=True
    ).drop_duplicates()
    if parent.geno_id.duplicated().any():
        raise ValueError("The parent mapping differs across rows of the same fold")
    return index.merge(parent, on="geno_id", how="left", validate="one_to_one")


def training_design(train, genotype_count, i_train):
    env = pd.Categorical(train.env_id).codes
    rows = np.arange(len(train))
    y = train["yield"].to_numpy(dtype=float)
    n_env = int(env.max()) + 1
    incidence = csr_matrix(
        (np.ones(len(train)), (env, i_train)), shape=(n_env, genotype_count)
    )
    counts = np.asarray(incidence.sum(axis=0)).ravel()
    env_n = np.asarray(incidence.sum(axis=1)).ravel()
    y_by_env = np.bincount(env, weights=y)
    y_by_line = np.bincount(i_train, weights=y, minlength=genotype_count)
    return rows, env, incidence, counts, env_n, y, y_by_env, y_by_line


def reduced_design(frame, count, i_train):
    _, _, incidence, counts, env_n, y, y_env, y_line = training_design(
        frame, count, i_train
    )
    covariate = incidence.toarray() / np.sqrt(env_n[:, None])
    H = np.diag(counts) - covariate.T @ covariate
    values, vectors = eigh(H, check_finite=False, overwrite_a=True)
    positive = values > max(float(values[-1]), 1.0) * 1e-10
    roots = np.sqrt(values[positive])
    T = vectors[:, positive] * roots
    rhs = y_line - incidence.T @ (y_env / env_n)
    z = (vectors[:, positive].T @ rhs) / roots
    ss = float(y @ y - np.dot(y_env, y_env / env_n))
    return T, z, ss, len(y) - len(env_n), counts, float(y.mean())


def nystrom(k, ke, train, target, positions, knots):
    g, e = train.geno_idx.to_numpy(), train.env_idx.to_numpy()
    i, j = g[knots], e[knots]
    small = k[i[:, None], positions[knots][None, :]] * ke[j[:, None], j[None, :]]
    w, v = eigh((small + small.T) * 0.5, check_finite=True)
    retained = w > max(1e-7, 1e-6 * w[-1])
    basis = (v[:, retained] / np.sqrt(w[retained])).astype(np.float32)
    if not basis.shape[1]:
        return None
    a = (k[g[:, None], positions[knots][None, :]] * ke[e[:, None], j[None, :]]) @ basis
    b = (
        k[target.geno_idx.to_numpy()[:, None], positions[knots][None, :]]
        * ke[target.env_idx.to_numpy()[:, None], j[None, :]]
    ) @ basis
    return a, b, basis


class StableREML(ProfiledREML):
    """Preserve the underlying kernels while guarding float32 roundoff in projection."""

    def stabilize(self):
        self.loading = []
        for covariance in self.cov:
            diagonal = covariance.ravel()[:: self.n + 1]
            if not np.shares_memory(diagonal, covariance):
                diagonal = covariance.diagonal()
                diagonal.setflags(write=True)
            previous = 0.0
            for loading in (1e-6, 1e-5, 1e-4, 0.001, 0.01):
                diagonal += loading - previous
                previous = loading
                try:
                    trial = covariance.copy(order="F")
                    cho_factor(trial, lower=True, overwrite_a=True, check_finite=False)
                    self.loading.append(loading)
                    break
                except np.linalg.LinAlgError:
                    continue
            else:
                raise FloatingPointError(
                    "Projected relationship kernel exceeded roundoff allowance"
                )

    def optimize(self):
        from scipy.optimize import minimize

        size = len(self.cov)
        self.stabilize()
        trace = []
        bounds = [(np.log(0.005), np.log(5.0))] + [(-16.0, np.log(6.0))] * size
        for residual in (0.50, 0.75, 0.25):
            initial = np.log([residual, *([(1 - residual) / size] * size)])
            result = minimize(
                self.loss,
                initial,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 110, "ftol": 5e-8, "gtol": 1e-4},
            )
            trace.append(
                dict(
                    converged=bool(result.success),
                    message=str(result.message),
                    iterations=int(result.nit),
                    objective=float(result.fun) if np.isfinite(result.fun) else None,
                )
            )
            if result.success and np.isfinite(result.fun):
                variance = np.exp(result.x)
                factor = cho_factor(
                    self.matrix(variance), lower=True, check_finite=False
                )
                alpha = cho_solve(factor, self.y, check_finite=False)
                return (
                    variance,
                    alpha,
                    dict(
                        attempts=trace,
                        projected_diagonal_load=self.loading,
                        residual_variance_floor=0.005,
                    ),
                )
        raise RuntimeError(f"REML did not converge: {trace}")

    def fit(self):
        variance, alpha, trace = self.optimize()
        coefficients = self.T @ alpha
        value = sum(v * (k @ coefficients) for v, k in zip(variance[1:], self.blocks))
        return value, variance, trace


class JointREML(StableREML):
    """Restricted likelihood in the joined genotype-incidence and interaction space."""

    def __init__(
        self, blocks, transform, reduced_y, ss, df, refs, features, train, positions
    ):
        y = train["yield"].to_numpy(dtype="d")
        env = pd.factorize(train.env_idx, sort=True)[0]
        counts = np.bincount(env).astype(float)
        centered = np.concatenate([p[0] for p in features], axis=1).astype(float)
        sums = np.zeros((len(counts), centered.shape[1]))
        np.add.at(sums, env, centered)
        centered -= sums[env] / counts[env, None]
        cross = np.zeros((len(refs), centered.shape[1]))
        np.add.at(cross, positions, centered)
        q_cross = (transform / np.sum(transform**2, axis=0)).T @ cross
        remainder = centered.T @ centered - q_cross.T @ q_cross
        u, z = eigh((remainder + remainder.T) * 0.5, check_finite=True)
        ok = u > max(1.0, float(u[-1])) * 1e-9
        roots = np.sqrt(u[ok])
        weights = z[:, ok] / roots
        extra_y = (centered.T @ y - q_cross.T @ reduced_y) @ weights
        self.y = np.r_[reduced_y, extra_y]
        self.complement = max(0.0, ss - float(self.y @ self.y))
        self.n = len(self.y)
        self.extra_df = df - self.n
        self.eye = np.eye(self.n)
        base_dims = transform.shape[1]
        self.cov = []
        for k in blocks:
            full = np.zeros((self.n, self.n))
            projected = transform.T @ (k[refs] @ transform)
            full[:base_dims, :base_dims] = (projected + projected.T) * 0.5
            self.cov.append(full)
        coordinates = np.vstack([q_cross, roots[:, None] * z[:, ok].T])
        widths = np.cumsum([0, *[a.shape[1] for a, _, _ in features]])
        self.coords = [coordinates[:, i:j] for i, j in zip(widths[:-1], widths[1:])]
        self.cov.extend([x @ x.T for x in self.coords])
        self.T, self.blocks, self.extra = transform, blocks, features

    def fit(self):
        var, alpha, trace = self.optimize()
        line_coefficient = self.T @ alpha[: self.T.shape[1]]
        main = sum(v * (k @ line_coefficient) for v, k in zip(var[1:], self.blocks))
        interaction = sum(
            v * (pair[1] @ (coords.T @ alpha))
            for v, pair, coords in zip(
                var[1 + len(self.blocks) :], self.extra, self.coords
            )
        )
        self.coef = [
            v * pair[2] @ (coords.T @ alpha)
            for v, pair, coords in zip(
                var[1 + len(self.blocks) :], self.extra, self.coords
            )
        ]
        return main, interaction, var, trace


def env_kernel(env, y, checked_array):
    """Mean of five Gaussian kernels with bandwidths fitted on past trials."""
    raw = checked_array(y, "weather")
    extra = checked_array(y, "extra")
    past = env.year.values < y

    def rbf(x):
        x = norm(x, past)
        d = pdist(x[past], "sqeuclidean")
        h = np.median(d[d > 0]) if (d > 0).any() else 1.0
        return np.exp(-cdist(x, x, "sqeuclidean") / (2 * h)).astype("f")

    thermal = np.cumsum(raw[:, :, 7], 1)
    stage = np.digitize(thermal, [620, 900])

    def pool(x):
        return np.column_stack(
            [
                np.einsum("ij,ijk->ik", stage == k, x)
                / (stage == k).sum(1)[:, None].clip(1)
                for k in range(3)
            ]
        )

    views = dict(
        pheno=pool(raw[:, :, [0, 1, 2, 3, 7, 12, 13, 14]]),
        stress=pool(raw[:, :, [8, 9, 10, 11, 14]]),
        geo=env[["Latitude", "Longitude", "doy", "irr"]].values,
        water=pool(extra[:, :, :3]),
        light=pool(extra[:, :, 3:]),
    )
    return np.mean([rbf(x) for x in views.values()], axis=0)


def predict(a, b, g, e, m, s, Y, arr, missing):
    if m not in ("GBLUP", "GBLUP-G×E", "MK-GE", "main_anchor", "interaction_anchor"):
        raise ValueError(f"Unknown kernel model: {m}")
    only = m in ("GBLUP", "GBLUP-G×E")
    refs = np.unique(a.geno_idx)
    ks = [Kernel("G", arr(Y, "HDG")[:, refs])]
    if not only:
        gg = hydrate_parents(a, b, g)
        ks += [
            Kernel("D", arr(Y, "HDD")[:, refs]),
            Kernel("RBF", arr(Y, "HDR")[:, refs]),
        ]
        ks += parent_kernels(gg, refs)
    blocks, names, skip = normalized_blocks(ks, refs)
    assert "G" in names
    pos = np.searchsorted(refs, a.geno_idx.values)
    a = a.copy()
    a["yield"] = z(a.yield_mgha, a)
    T, r, ss, df, _, _ = reduced_design(a, len(refs), pos)
    if m in ("GBLUP", "main_anchor"):
        line, var, trace = StableREML(blocks, T, r, ss, df, refs).fit()
        dev = 0.0
    else:
        ke = env_kernel(e, Y, arr)
        kn = np.sort(
            np.random.default_rng(805 + s - 42).choice(
                len(a), 256 if m == "interaction_anchor" else 512, replace=False
            )
        )
        feats = [
            nystrom(blocks[j], ke, a, b, pos, kn)
            for j, n in enumerate(names)
            if n in ("G", "RBF") or n.startswith("GCA")
        ]
        assert feats and all(x is not None for x in feats)
        line, dev, var, trace = JointREML(
            blocks, T, r, ss, df, refs, feats, a, pos
        ).fit()
    assert trace["attempts"][-1]["converged"] and np.isfinite(var).all()
    l = line[b.geno_idx.values]
    raw = l + dev
    if only:
        missing = missing[b.geno_idx.values]
        assert np.allclose(raw[missing], 0, atol=1e-7)
        raw[missing] = 0
    return z(raw, b), z(l, b)


def rk(tr, t, e, y, s, arr, missing, log):
    miss = missing[t.geno_idx.values]

    refs = np.unique(tr.geno_idx)
    mat = arr(y, "HDR")[:, refs].copy()
    mat[missing, :] = 0
    mat[:, missing[refs]] = 0
    blocks, names, skip = normalized_blocks([Kernel("RBF", mat)], refs)
    assert len(names) == 1 and not skip
    blocks[0][missing, :] = 0
    blocks[0][:, missing[refs]] = 0
    pos = np.searchsorted(refs, tr.geno_idx.values)
    a = tr.copy()
    a["yield"] = z(a.yield_mgha, a)
    T, r, ss, df, _, _ = reduced_design(a, len(refs), pos)
    ke = env_kernel(e, y, arr)
    kn = np.sort(np.random.default_rng(805 + s - 42).choice(len(a), 512, replace=False))
    feat = nystrom(blocks[0], ke, a, t, pos, kn)
    assert feat is not None
    line, dev, var, trace = JointREML(blocks, T, r, ss, df, refs, [feat], a, pos).fit()
    assert (
        trace["attempts"][-1]["converged"] and len(var) == 3 and np.isfinite(var).all()
    )
    raw = line[t.geno_idx.values] + dev
    assert np.allclose(raw[miss], 0, atol=1e-7)
    raw[miss] = 0.0
    log.update(variance=var.tolist(), rank=int(feat[2].shape[1]), knots=512)
    return z(raw, t)
