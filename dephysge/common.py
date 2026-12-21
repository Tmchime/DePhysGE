import numpy as np
import pandas as pd


def std_env(values, env):
    s = pd.Series(np.asarray(values, dtype=float))
    grouped = s.groupby(np.asarray(env), sort=False)
    return (
        (s - grouped.transform("mean"))
        / np.sqrt(grouped.transform("var").fillna(0) + 1e-6)
    ).to_numpy()


def climate(fixed, env, year):
    x = np.asarray(fixed[:, :, :, 1], dtype=np.float32).reshape(len(env), -1)
    hist = x[env.year.to_numpy() < year]
    return np.clip((x - hist.mean(0)) / hist.std(0).clip(1e-4), -8, 8)


def norm(x, ii):
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x), x, np.nan)
    mu = np.nan_to_num(np.nanmean(x[ii], axis=0))
    sd = np.nan_to_num(np.nanstd(x[ii], axis=0))
    return np.clip(
        (np.where(np.isfinite(x), x, mu) - mu) / np.where(sd > 1e-4, sd, 1), -6, 6
    ).astype("f")


def calibrator(train, features, tune=False):
    mean = train.groupby("env_idx").yield_mgha.agg(["mean", "std"])
    mean["std"] = mean["std"].fillna(0.25).clip(lower=0.25)
    env = mean.index.to_numpy(dtype=int)
    yy = np.column_stack((mean["mean"].to_numpy(), np.log(mean["std"].to_numpy())))
    x = np.asarray(features, dtype=np.float64)
    yr = train.groupby("env_idx").year.first().loc[env].to_numpy()

    def estimate(i, j, lam):
        xx, y = x[env[i]], yy[i]
        offset = xx.mean(0)
        scale = xx.std(0).clip(1e-4)
        norm = np.clip((xx - offset) / scale, -8, 8)
        coeff = np.linalg.solve(
            norm.T @ norm + lam * np.eye(x.shape[1]), norm.T @ (y - y.mean(0))
        )
        return y.mean(0) + np.clip((x[j] - offset) / scale, -8, 8) @ coeff

    lam = float(2 * x.shape[1])
    if tune:
        trials = []
        for option in (8.0, 32.0, 128.0, 512.0):
            losses = []
            for cutoff in np.unique(yr)[2:]:
                prior, valid = yr < cutoff, yr == cutoff
                p = estimate(prior, env[valid], option)
                losses.append(
                    np.mean(np.square(p[:, 0] - yy[valid, 0]))
                    + 0.25 * np.mean(np.square(p[:, 1] - yy[valid, 1]))
                )
            if losses:
                trials.append((float(np.mean(losses)), option))
        if trials:
            lam = min(trials)[1]
    fit = estimate(np.ones(len(yr), dtype=bool), np.arange(len(x)), lam)
    scale = np.exp(np.clip(fit[:, 1], yy[:, 1].min(), yy[:, 1].max()))
    return fit[:, 0], scale, lam


def z(x, frame):
    return std_env(x, frame.env_id)
