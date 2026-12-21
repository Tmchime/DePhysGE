"""Build fold-specific weather inputs without borrowing future-year climatology."""

import warnings

import numpy as np

RAW = {
    "tmin": "T2M_MIN",
    "tmax": "T2M_MAX",
    "precip": "PRECTOTCORR",
    "radiation": "ALLSKY_SFC_SW_DWN",
    "rh": "RH2M",
    "dew": "T2MDEW",
}
FIELDS = (
    "tmin",
    "tmax",
    "precip",
    "radiation",
    "rh",
    "dew",
    "ra",
    "gdd",
    "kdd30",
    "kdd32",
    "night",
    "vpd",
    "et0",
    "water_balance",
    "ptq",
)
# Missing values have code 0. Valid values retain the source of the weakest input.
SOURCE = {
    0: "missing",
    1: "observed",
    2: "physical_proxy",
    3: "historical_site",
    4: "historical_region",
    5: "historical_global",
}
STAGES = ((0, 28), (28, 55), (55, 90), (90, 140))


def ra_daily(latitude, doy):
    phi = np.deg2rad(latitude)
    j = 2 * np.pi * doy / 365
    dr = 1 + 0.033 * np.cos(j)
    dec = 0.409 * np.sin(j - 1.39)
    omega = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    return np.maximum(
        (24 * 60 / np.pi)
        * 0.0820
        * dr
        * (
            omega * np.sin(phi) * np.sin(dec)
            + np.cos(phi) * np.cos(dec) * np.sin(omega)
        ),
        0,
    )


def derive(values, codes, ra, dew_offset):
    low, high, rain, sun, rh, dew = values.T.copy()
    tmid = (low + high) / 2
    hours = np.arange(24, dtype=float) + 0.5
    temp = tmid[:, None] + ((high - low) / 2)[:, None] * np.cos(
        2 * np.pi * (hours - 15) / 24
    )
    gdd = np.maximum((np.clip(low, 10, 30) + np.clip(high, 10, 30)) / 2 - 10, 0)
    k30 = np.maximum(temp - 30, 0).mean(axis=1)
    k32 = np.maximum(temp - 32, 0).mean(axis=1)
    night = np.maximum(low - 20, 0)
    es = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))
    ea = np.where(
        np.isfinite(dew),
        es(dew),
        np.where(np.isfinite(rh), rh / 100 * es(tmid), es(low - dew_offset)),
    )
    vpd = np.maximum(es(tmid) - ea, 0)
    et0 = (
        0.0023
        * np.maximum(tmid + 17.8, 0)
        * np.sqrt(np.maximum(high - low, 0))
        * 0.408
        * ra
    )
    out = np.column_stack(
        (
            low,
            high,
            rain,
            sun,
            rh,
            dew,
            ra,
            gdd,
            k30,
            k32,
            night,
            vpd,
            et0,
            rain - et0,
            sun / np.maximum(gdd, 1),
        )
    )
    temp_code = np.maximum(codes[:, 0], codes[:, 1])
    vpd_code = np.maximum(
        temp_code,
        np.where(
            np.isfinite(dew), codes[:, 5], np.where(np.isfinite(rh), codes[:, 4], 2)
        ),
    )
    recipe = np.column_stack(
        (
            codes,
            np.full(len(low), 2),
            temp_code,
            temp_code,
            temp_code,
            codes[:, 0],
            vpd_code,
            np.maximum(temp_code, 2),
            np.maximum.reduce([temp_code, codes[:, 2], np.full(len(low), 2)]),
            np.maximum(codes[:, 3], temp_code),
        )
    ).astype(np.uint8)
    recipe[~np.isfinite(out)] = 0
    return out.astype(np.float32), recipe


def block_summary(values, valid, bounds):
    rows = []
    for lo, hi in bounds:
        a = np.where(valid[lo:hi], values[lo:hi], np.nan)
        count = np.isfinite(a).sum(axis=0)
        out = np.zeros((len(FIELDS), 4), dtype=np.float32)
        if len(a):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[:, 0] = np.nansum(a, axis=0)
                out[:, 1] = np.nan_to_num(np.nanmean(a, axis=0), nan=0.0)
                out[:, 2] = np.nan_to_num(np.nanmax(a, axis=0), nan=0.0)
        out[:, 3] = count
        sun_i, gdd_i, ptq_i = (
            FIELDS.index(name) for name in ("radiation", "gdd", "ptq")
        )
        both = valid[lo:hi, sun_i] & valid[lo:hi, gdd_i]
        out[ptq_i, 1] = (
            (np.sum(a[both, sun_i]) / max(np.sum(a[both, gdd_i]), 1))
            if both.any()
            else 0
        )
        out[ptq_i, 3] = both.sum()
        rows.append(out)
    return np.stack(rows)
