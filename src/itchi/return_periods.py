"""
Return periods of precipitation for ITCHI (climatology of rainfall rarity).

The hazard of a rainfall amount is expressed as how often it is reached at the
same pixel, not as a percentile of wet windows. Two estimators per pixel and
duration d (6, 24, 72 h):

1. Annual (seasonal) maxima + GEV (block maxima)
   M_y = max of R_d in season y (May-November). T(x) = 1 / P(M > x): the
   return period in years. Reliable for T >= 2 years; with 26 seasons the
   empirical estimate is usable up to ~10 years and the GEV extrapolates.

2. Declustered peaks over threshold + GPD (POT)
   Independent events: peaks of R_d separated by at least ``min_separation``
   steps. The K largest peaks of the record define the threshold u (the
   (K+1)-th peak) and the excesses are fitted with a generalized Pareto
   distribution. lambda(x) = mean number of events per season with peak >= x;
   R(x) = 1 / lambda(x) is the mean recurrence interval in years, valid also
   below one year (e.g. R = 0.33 years: three events per season).

   For a Poisson number of events, the two scales are related by
   T = 1 / (1 - exp(-1 / R)) (annual_return_period).

Conventions
-----------
- Arrays have time (or sample) on axis 0 and any number of trailing pixel axes.
- Shape parameter xi follows Coles (2001): xi > 0 heavy tail, xi < 0 bounded.
  Hosking's k = -xi is used internally by the L-moment estimators.
- Pure NumPy (no SciPy, no xarray) so it runs inside dask blocks and in tests.

References
----------
Coles, S. (2001). An Introduction to Statistical Modeling of Extreme Values.
    Springer. https://doi.org/10.1007/978-1-4471-3675-0
Hosking, J. R. M. (1990). L-moments: analysis and estimation of distributions
    using linear combinations of order statistics. J. R. Stat. Soc. B, 52(1),
    105-124. https://doi.org/10.1111/j.2517-6161.1990.tb01775.x
Burn, D. H. (1990). Evaluation of regional flood frequency analysis with a
    region of influence approach. Water Resources Research, 26(10), 2257-2265.
    https://doi.org/10.1029/WR026i010p02257
Hosking, J. R. M. and Wallis, J. R. (1997). Regional Frequency Analysis: An
    Approach Based on L-Moments. Cambridge University Press.
    https://doi.org/10.1017/CBO9780511529443
Hosking, J. R. M. and Wallis, J. R. (1987). Parameter and quantile estimation
    for the generalized Pareto distribution. Technometrics, 29(3), 339-349.
    https://doi.org/10.1080/00401706.1987.10488243
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

EULER_GAMMA: float = 0.5772156649015329
_gamma = np.vectorize(math.gamma, otypes=[float])


# ============================================================
# Series operations (axis 0 = time, contiguous 6-h steps)
# ============================================================


def running_sum(x: np.ndarray, n: int) -> np.ndarray:
    """
    R(t) = x(t) + x(t-1) + ... + x(t-n+1) along axis 0.

    NaN if any of the n steps is NaN or if t < n - 1 (start of the series).
    """
    x = np.asarray(x, dtype=float)
    if n < 1:
        raise ValueError(f"n must be >= 1: {n}")
    if n == 1:
        return x.copy()
    out = np.full_like(x, np.nan)
    if x.shape[0] >= n:
        acc = x[n - 1:].copy()
        for k in range(1, n):
            acc += x[n - 1 - k:x.shape[0] - k]
        out[n - 1:] = acc
    return out


def declustered_peaks(x: np.ndarray, min_separation: int, threshold: float = 1.0) -> np.ndarray:
    """
    Independent event peaks along axis 0.

    A step t is a peak if x(t) >= threshold and x(t) is the largest value in
    [t - min_separation, t + min_separation]; on ties the first occurrence
    wins. Two peaks are therefore at least min_separation + 1 steps apart.

    Parameters
    ----------
    x : numpy.ndarray
        Series (time, ...) of one season; NaN = missing.
    min_separation : int
        Half-width of the window in steps (e.g. 8 steps = 48 h for 6-h data).
    threshold : float, default=1.0
        Minimum peak value (wet window).

    Returns
    -------
    numpy.ndarray
        Same shape as x: the peak value at peaks, NaN elsewhere.
    """
    x = np.asarray(x, dtype=float)
    v = np.where(np.isfinite(x), x, -np.inf)
    nt = v.shape[0]
    before = np.full_like(v, -np.inf)       # max over [t-s, t-1]
    after = np.full_like(v, -np.inf)        # max over [t+1, t+s]
    for s in range(1, min(min_separation, nt - 1) + 1):
        before[s:] = np.maximum(before[s:], v[:nt - s])
        after[:nt - s] = np.maximum(after[:nt - s], v[s:])
    peak = np.isfinite(x) & (x >= threshold) & (v > before) & (v >= after)
    return np.where(peak, x, np.nan)


def update_top_k(top: np.ndarray | None, candidates: np.ndarray, k: int) -> np.ndarray:
    """
    Keep the k largest values along axis 0, sorted in descending order.

    NaN means "no value"; the result is NaN-padded where fewer than k values
    exist.
    """
    c = np.asarray(candidates, dtype=float)
    pool = c if top is None else np.concatenate([np.asarray(top, dtype=float), c], axis=0)
    filled = np.where(np.isfinite(pool), pool, -np.inf)
    if filled.shape[0] > k:
        filled = -np.partition(-filled, k - 1, axis=0)[:k]
    filled = -np.sort(-filled, axis=0)
    if filled.shape[0] < k:
        pad = np.full((k - filled.shape[0],) + filled.shape[1:], -np.inf)
        filled = np.concatenate([filled, pad], axis=0)
    return np.where(np.isfinite(filled), filled, np.nan)


def count_at_or_above(peaks: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """
    Number of peaks >= each threshold along axis 0.

    Parameters
    ----------
    peaks : numpy.ndarray
        (time, ...) peak values, NaN where there is no peak.
    thresholds : numpy.ndarray
        (n_thresholds, ...) thresholds per pixel; NaN gives a count of 0
        (mask afterwards).

    Returns
    -------
    numpy.ndarray
        (n_thresholds, ...) integer counts.
    """
    p = np.asarray(peaks, dtype=float)
    thr = np.asarray(thresholds, dtype=float)
    with np.errstate(invalid="ignore"):
        return (p[None, ...] >= thr[:, None, ...]).sum(axis=1)


def seasonal_maximum(x: np.ndarray, min_valid_fraction: float = 0.9) -> np.ndarray:
    """
    Maximum along axis 0; NaN if less than min_valid_fraction of the steps
    are valid (a truncated season would bias the maximum low).
    """
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x).mean(axis=0)
    with np.errstate(invalid="ignore"):
        m = np.max(np.where(np.isfinite(x), x, -np.inf), axis=0)
    return np.where((valid >= min_valid_fraction) & np.isfinite(m), m, np.nan)


# ============================================================
# Sample L-moments (NaN-aware, axis 0)
# ============================================================


def sample_lmoments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Unbiased sample L-moments l1, l2, l3 and sample size n along axis 0.

    Uses the probability-weighted moments b0, b1, b2 of the ascending order
    statistics (Hosking, 1990); NaN values are ignored pixel by pixel.
    """
    x = np.asarray(x, dtype=float)
    s = np.sort(x, axis=0)                       # NaN last
    n = np.isfinite(x).sum(axis=0).astype(float)
    i = np.arange(1, x.shape[0] + 1, dtype=float).reshape((-1,) + (1,) * (x.ndim - 1))
    ok = i <= n
    xs = np.where(ok, s, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        b0 = xs.sum(axis=0) / n
        b1 = (xs * (i - 1)).sum(axis=0) / (n * (n - 1))
        b2 = (xs * (i - 1) * (i - 2)).sum(axis=0) / (n * (n - 1) * (n - 2))
    l1 = b0
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    bad = n < 3
    return (np.where(bad, np.nan, l1), np.where(bad, np.nan, l2),
            np.where(bad, np.nan, l3), n)


# ============================================================
# GEV (seasonal maxima)
# ============================================================


def fit_gev_lmoments(
    maxima: np.ndarray,
    min_n: int = 15,
    xi_bounds: tuple[float, float] = (-0.5, 0.5),
) -> dict[str, np.ndarray]:
    """
    GEV parameters from seasonal maxima by L-moments (Hosking, 1990).

    Parameters
    ----------
    maxima : numpy.ndarray
        Seasonal maxima (n_seasons, ...).
    min_n : int, default=15
        Minimum number of valid seasons; NaN parameters below it.
    xi_bounds : tuple, default=(-0.5, 0.5)
        Bounds of the shape parameter. With ~26 seasons the at-site shape is
        very uncertain; the bounds avoid absurd extrapolations. The location
        and scale are recomputed for the bounded shape.

    Returns
    -------
    dict
        "xi", "sigma", "mu", "n", "xi_clipped" (bool).
    """
    l1, l2, l3, n = sample_lmoments(maxima)
    with np.errstate(invalid="ignore", divide="ignore"):
        t3 = l3 / l2
        c = 2.0 / (3.0 + t3) - math.log(2.0) / math.log(3.0)
        k = 7.8590 * c + 2.9554 * c ** 2                 # Hosking's k = -xi
    k_clip = np.clip(k, -xi_bounds[1], -xi_bounds[0])
    clipped = np.isfinite(k) & (k_clip != k)
    small = np.abs(k_clip) < 1e-6
    k_safe = np.where(small, 1.0, k_clip)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        g = _gamma(1.0 + k_safe)
        alpha = np.where(small, l2 / math.log(2.0), l2 * k_safe / ((1.0 - 2.0 ** (-k_safe)) * g))
        zeta = np.where(small, l1 - EULER_GAMMA * alpha, l1 - alpha * (1.0 - g) / k_safe)
    ok = (n >= min_n) & np.isfinite(alpha) & (alpha > 0)
    return {
        "xi": np.where(ok, -k_clip, np.nan),
        "sigma": np.where(ok, alpha, np.nan),
        "mu": np.where(ok, zeta, np.nan),
        "n": n,
        "xi_clipped": ok & clipped,
    }


def gev_return_level(T: float | np.ndarray, xi, sigma, mu) -> np.ndarray:
    """
    Value exceeded with probability 1/T per season (T in years, T > 1).
    """
    T = np.asarray(T, dtype=float)
    if np.any(T <= 1.0):
        raise ValueError("GEV return periods must be > 1 year.")
    y = -np.log(1.0 - 1.0 / T)
    xi, sigma, mu = (np.asarray(a, dtype=float) for a in (xi, sigma, mu))
    small = np.abs(xi) < 1e-6
    xi_safe = np.where(small, 1.0, xi)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.where(small, mu - sigma * np.log(y), mu + sigma / xi_safe * (y ** (-xi_safe) - 1.0))


def gev_return_period(x, xi, sigma, mu) -> np.ndarray:
    """
    T(x) = 1 / P(seasonal maximum > x), in years (inf beyond an upper bound).
    """
    x, xi, sigma, mu = (np.asarray(a, dtype=float) for a in (x, xi, sigma, mu))
    z = (x - mu) / sigma
    small = np.abs(xi) < 1e-6
    xi_safe = np.where(small, 1.0, xi)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        base = 1.0 + xi_safe * z
        t = np.where(small, np.exp(-z), np.where(base > 0, base ** (-1.0 / xi_safe), 0.0))
        t = np.where((~small) & (xi_safe > 0) & (base <= 0), np.inf, t)   # below the lower bound
        p_exceed = -np.expm1(-t)                                          # 1 - exp(-t)
        T = 1.0 / p_exceed
    return np.where(np.isfinite(x) & np.isfinite(sigma), T, np.nan)


# ============================================================
# GPD on declustered peaks (POT)
# ============================================================


def threshold_excesses(top: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Threshold and excesses of the K+1 largest peaks (descending, NaN-padded).

    u is the last finite peak (the (K+1)-th when there are K+1 peaks), the
    excesses are the peaks above it minus u (NaN-padded) and n_exc their
    number per pixel.
    """
    top = np.asarray(top, dtype=float)
    finite = np.isfinite(top)
    n_peaks = finite.sum(axis=0)
    idx_u = np.clip(n_peaks - 1, 0, None)
    u = np.take_along_axis(top, idx_u[None, ...], axis=0)[0]
    n_exc = np.maximum(n_peaks - 1, 0)
    rows = np.arange(top.shape[0]).reshape((-1,) + (1,) * (top.ndim - 1))
    exc = np.where(finite & (rows < n_exc), top - u, np.nan)
    return u, exc, n_exc


def fit_gpd_top_k(
    top: np.ndarray,
    n_seasons: float | np.ndarray,
    xi_bounds: tuple[float, float] = (-0.5, 0.5),
    min_excesses: int = 20,
) -> dict[str, np.ndarray]:
    """
    GPD fitted to the K largest declustered peaks above the (K+1)-th.

    Parameters
    ----------
    top : numpy.ndarray
        Peaks sorted in descending order (K+1, ...), NaN-padded.
    n_seasons : float or numpy.ndarray
        Number of seasons of the record (per pixel if it varies).
    xi_bounds : tuple, default=(-0.5, 0.5)
        Bounds of the shape parameter (scale recomputed if bounded).
    min_excesses : int, default=20
        Minimum number of excesses; NaN parameters below it.

    Returns
    -------
    dict
        "u" (threshold, mm), "sigma", "xi", "rate" (events per season above
        u), "n_exc", "xi_clipped" (bool).
    """
    u, exc, n_exc = threshold_excesses(top)

    l1, l2, _, _ = sample_lmoments(exc)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = l1 / l2 - 2.0                               # Hosking's k = -xi
    xi = np.clip(-k, xi_bounds[0], xi_bounds[1])
    clipped = np.isfinite(k) & (xi != -k)
    sigma = (1.0 - xi) * l1                             # mean excess = sigma / (1 - xi)
    ok = (n_exc >= min_excesses) & np.isfinite(sigma) & (sigma > 0)
    rate = n_exc / np.asarray(n_seasons, dtype=float)
    return {
        "u": np.where(ok, u, np.nan),
        "sigma": np.where(ok, sigma, np.nan),
        "xi": np.where(ok, xi, np.nan),
        "rate": np.where(ok, rate, np.nan),
        "n_exc": n_exc,
        "xi_clipped": ok & clipped,
    }


def pot_return_level(R: float | np.ndarray, u, sigma, xi, rate) -> np.ndarray:
    """
    Value reached on average once every R years (lambda = 1 / R events per
    season). NaN where 1 / R > rate (more frequent than the threshold: use
    percentiles there).
    """
    R = np.asarray(R, dtype=float)
    u, sigma, xi, rate = (np.asarray(a, dtype=float) for a in (u, sigma, xi, rate))
    ratio = rate * R                                    # lambda_u / lambda
    small = np.abs(xi) < 1e-6
    xi_safe = np.where(small, 1.0, xi)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        x = np.where(small, u + sigma * np.log(ratio), u + sigma / xi_safe * (ratio ** xi_safe - 1.0))
    return np.where(ratio >= 1.0, x, np.nan)


def pot_recurrence_interval(x, u, sigma, xi, rate) -> np.ndarray:
    """
    Mean recurrence interval R(x) = 1 / lambda(x), in years.

    lambda(x) = rate * [1 + xi (x - u) / sigma]^(-1/xi) for x >= u. Below the
    threshold the GPD does not apply: returns NaN (R < 1 / rate). Above an
    upper bound (xi < 0) returns inf.
    """
    x, u, sigma, xi, rate = (np.asarray(a, dtype=float) for a in (x, u, sigma, xi, rate))
    z = (x - u) / sigma
    small = np.abs(xi) < 1e-6
    xi_safe = np.where(small, 1.0, xi)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        base = 1.0 + xi_safe * z
        surv = np.where(small, np.exp(-z), np.where(base > 0, base ** (-1.0 / xi_safe), 0.0))
        R = 1.0 / (rate * surv)
    return np.where(np.isfinite(x) & (x >= u) & np.isfinite(sigma), R, np.nan)


def empirical_pot_level(top: np.ndarray, n_seasons: float, R: Sequence[float]) -> np.ndarray:
    """
    Empirical value reached once every R years: the (R^-1 * n_seasons)-th
    largest peak, interpolated linearly between ranks (rank m <-> lambda =
    m / n_seasons). NaN where the rank exceeds the stored peaks or is < 1.
    """
    top = np.asarray(top, dtype=float)
    out = []
    for r in np.atleast_1d(np.asarray(R, dtype=float)):
        m = n_seasons / r                     # fractional rank, 1-based
        if m < 1.0 or m > top.shape[0]:
            out.append(np.full(top.shape[1:], np.nan))
            continue
        lo = int(math.floor(m)) - 1
        hi = min(lo + 1, top.shape[0] - 1)
        w = m - math.floor(m)
        out.append((1.0 - w) * top[lo] + w * top[hi])
    return np.stack(out, axis=0)


# ============================================================
# Conversions
# ============================================================


def annual_return_period(R) -> np.ndarray:
    """
    Return period of the seasonal maximum from the mean recurrence interval of
    events (Poisson events): T = 1 / (1 - exp(-1/R)). R = 1 -> T = 1.58.
    """
    R = np.asarray(R, dtype=float)
    with np.errstate(divide="ignore"):
        return 1.0 / -np.expm1(-1.0 / R)


def recurrence_from_annual(T) -> np.ndarray:
    """Inverse of annual_return_period: R = -1 / ln(1 - 1/T), T > 1."""
    T = np.asarray(T, dtype=float)
    return -1.0 / np.log1p(-1.0 / T)


def events_per_season_above_percentile(q: float, wet_frequency, windows_per_season: float,
                                       duration_h: int = 6) -> np.ndarray:
    """
    Rough number of independent events per season above the wet-window
    percentile q: exceedances (1 - q) * wet_frequency * windows, divided by
    the overlap of consecutive d-hour windows (d / 6). It ignores the
    clustering of exceedances within one storm, so it is an upper bound.
    """
    return (1.0 - q) * np.asarray(wet_frequency, dtype=float) * windows_per_season / (duration_h / 6)


# ============================================================
# v1.0: empirical rates on fixed levels, GPD with a common shape, bootstrap
# ============================================================


def default_rate_levels(lo: float = 1.0, hi: float = 2000.0, n: int = 56) -> np.ndarray:
    """
    Log-spaced rainfall levels (mm) for the empirical exceedance rate:
    1-2000 mm in 56 levels, about 15 % apart (same grid for every duration).
    """
    return np.round(np.geomspace(lo, hi, n), 3)


def count_on_levels(peaks: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """
    Number of peaks >= each level, with the same ascending levels for every
    pixel.

    Same result as count_at_or_above(peaks, levels[:, None, ...]), but as a
    histogram of the finite peaks (cost proportional to the number of peaks,
    not to time steps x levels).

    Parameters
    ----------
    peaks : numpy.ndarray
        (time, ...) peak values, NaN where there is no peak.
    levels : sequence of float
        Strictly increasing 1-D levels.

    Returns
    -------
    numpy.ndarray
        (n_levels, ...) int32 counts.
    """
    p = np.asarray(peaks, dtype=float)
    lv = np.asarray(levels, dtype=float)
    if lv.ndim != 1 or np.any(np.diff(lv) <= 0):
        raise ValueError("levels must be 1-D and strictly increasing.")
    cells = p.shape[1:]
    ncell = int(np.prod(cells, dtype=np.int64))
    flat = p.reshape(p.shape[0], ncell)
    finite = np.isfinite(flat)
    _, c_idx = np.nonzero(finite)                       # same C order as flat[finite]
    b = np.searchsorted(lv, flat[finite], side="right")  # number of levels <= value
    hist = np.bincount(b * ncell + c_idx, minlength=(lv.size + 1) * ncell)
    ge = np.cumsum(hist.reshape(lv.size + 1, ncell)[::-1], axis=0)[::-1]
    return ge[1:].reshape((lv.size,) + cells).astype(np.int32)


def gpd_rate(x, u, sigma, xi, rate) -> np.ndarray:
    """
    Exceedance rate lambda(x) = rate * [1 + xi (x - u) / sigma]^(-1/xi), in
    events per season, for x >= u; NaN below u; 0 beyond the upper bound
    (xi < 0).
    """
    x, u, sigma, xi, rate = (np.asarray(a, dtype=float) for a in (x, u, sigma, xi, rate))
    z = (x - u) / sigma
    small = np.abs(xi) < 1e-6
    xi_safe = np.where(small, 1.0, xi)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        base = 1.0 + xi_safe * z
        surv = np.where(small, np.exp(-z), np.where(base > 0, base ** (-1.0 / xi_safe), 0.0))
        lam = rate * surv
    return np.where(np.isfinite(x) & (x >= u) & np.isfinite(sigma), lam, np.nan)


def gpd_level(lam, u, sigma, xi, rate, rtol: float = 1e-9) -> np.ndarray:
    """
    Inverse of gpd_rate: the rainfall reached lam times per season. NaN where
    lam > rate (below the threshold; up to a relative tolerance rtol, so that
    lam = rate returns u despite rounding).
    """
    lam, u, sigma, xi, rate = (np.asarray(a, dtype=float) for a in (lam, u, sigma, xi, rate))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        ratio = rate / lam
        ok = ratio >= 1.0 - rtol
        ratio = np.maximum(ratio, 1.0)
        small = np.abs(xi) < 1e-6
        xi_safe = np.where(small, 1.0, xi)
        x = np.where(small, u + sigma * np.log(ratio), u + sigma / xi_safe * (ratio ** xi_safe - 1.0))
    return np.where(ok, x, np.nan)


def gpd_sigma_fixed_xi(
    excess: np.ndarray,
    xi,
    method: str = "ml",
    min_excesses: int = 20,
    n_iter: int = 40,
) -> np.ndarray:
    """
    GPD scale per pixel for a given (common) shape xi.

    Parameters
    ----------
    excess : numpy.ndarray
        Excesses over the threshold (n, ...), NaN-padded.
    xi : float or numpy.ndarray
        Shape (Coles sign), scalar or broadcastable to the pixel axes; > -1.
    method : {"ml", "lmom"}, default="ml"
        "ml": maximum likelihood, root of sum y / (sigma + xi y) = n / (1 + xi)
        (safeguarded Newton inside a bracket; the left side decreases with
        sigma). "lmom": sigma = (1 - xi) * mean excess, as fit_gpd_top_k.
    min_excesses : int, default=20
        NaN below this number of excesses.
    n_iter : int, default=40
        Newton/bisection iterations (ml).

    Returns
    -------
    numpy.ndarray
        sigma (mm), NaN where invalid.
    """
    y = np.asarray(excess, dtype=float)
    ok = np.isfinite(y)
    n = ok.sum(axis=0)
    y0 = np.where(ok, y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = y0.sum(axis=0) / n
    xi_b = np.broadcast_to(np.asarray(xi, dtype=float), mean.shape).astype(float)
    if np.any(xi_b <= -1.0):
        raise ValueError("xi must be > -1.")

    if method == "lmom":
        sigma = (1.0 - xi_b) * mean
    elif method == "ml":
        ymax = y0.max(axis=0)
        target = n / (1.0 + xi_b)
        lo = np.maximum(-xi_b * ymax, 0.0)                       # support: sigma + xi y > 0
        hi = (1.0 + xi_b) * mean + np.maximum(-xi_b, 0.0) * ymax  # g(hi) <= target
        s = np.clip((1.0 - xi_b) * mean, lo, hi)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for _ in range(n_iter):
                d = s + xi_b * y0
                g = (y0 / d).sum(axis=0)
                dg = -(y0 / d ** 2).sum(axis=0)
                h = g - target
                lo = np.where(h > 0, s, lo)
                hi = np.where(h <= 0, s, hi)
                step = s - h / dg
                inside = np.isfinite(step) & (step >= lo) & (step <= hi)
                s = np.where(inside, step, 0.5 * (lo + hi))
        sigma = s
    else:
        raise ValueError(f"method must be 'ml' or 'lmom': {method!r}")
    good = (n >= min_excesses) & np.isfinite(sigma) & (sigma > 0)
    return np.where(good, sigma, np.nan)


def gpd_loglik(excess: np.ndarray, sigma, xi) -> np.ndarray:
    """
    GPD log-likelihood per pixel (sum over axis 0, NaN excesses ignored);
    -inf outside the support, NaN where sigma is NaN.
    """
    y = np.asarray(excess, dtype=float)
    ok = np.isfinite(y)
    n = ok.sum(axis=0)
    sigma = np.asarray(sigma, dtype=float)
    xi_b = np.broadcast_to(np.asarray(xi, dtype=float), sigma.shape)
    small = np.abs(xi_b) < 1e-6
    xi_safe = np.where(small, 1.0, xi_b)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = xi_b * np.where(ok, y, 0.0) / sigma
        outside = (ok & (1.0 + a <= 0)).any(axis=0)
        term = np.where(small, np.where(ok, y, 0.0) / sigma, (1.0 + 1.0 / xi_safe) * np.log1p(np.maximum(a, -1 + 1e-300)))
        ll = -n * np.log(sigma) - np.where(ok, term, 0.0).sum(axis=0)
    ll = np.where(outside, -np.inf, ll)
    return np.where(np.isfinite(sigma), ll, np.nan)


def _golden_max(f, a: float, b: float, tol: float) -> float:
    """Maximum of a unimodal f on [a, b] by golden-section search."""
    r = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - r * (b - a), a + r * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - r * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + r * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def fit_common_xi(
    excess: np.ndarray,
    method: str = "lmom",
    xi_bounds: tuple[float, float] = (-0.5, 0.5),
    tol: float = 1e-4,
    min_excesses: int = 20,
) -> dict[str, np.ndarray | float]:
    """
    One GPD shape shared by all pixels, with the scale free per pixel.

    Parameters
    ----------
    excess : numpy.ndarray
        Excesses (n, ...) over each pixel's threshold, NaN-padded.
    method : {"lmom", "ml"}, default="lmom"
        "lmom": regional L-moments (Hosking and Wallis, 1997): the
        record-length weighted mean of the L-CV t = l2 / l1 of the excesses
        gives xi = 2 - 1 / t (GPD with lower bound 0), and
        sigma = (1 - xi) * l1 per pixel. "ml": joint maximum likelihood
        (profile over xi, sigma per pixel by gpd_sigma_fixed_xi). With one
        free sigma per pixel and ~80 excesses each, the joint ML shape is
        biased low by about 0.015 (incidental-parameter problem; Monte Carlo
        in tests), a bias that does not shrink with more pixels.
    xi_bounds : tuple, default=(-0.5, 0.5)
        Bounds of xi.
    tol : float, default=1e-4
        Tolerance in xi (ml).
    min_excesses : int, default=20
        Pixels with fewer excesses are left out (sigma NaN).

    Notes
    -----
    Pixels are treated as independent; neighbours share storms, so any
    within-sample precision of xi is optimistic. Use a season bootstrap
    (bootstrap_common_xi) for its uncertainty.

    Returns
    -------
    dict
        "xi" (float), "sigma" (pixel axes), "n_pixels", "at_bound" (bool).
    """
    y = np.asarray(excess, dtype=float)
    flat = y.reshape(y.shape[0], -1)
    n_pix = np.isfinite(flat).sum(axis=0)
    use = n_pix >= min_excesses
    if not use.any():
        raise ValueError("no pixel has enough excesses.")
    yu = flat[:, use]

    if method == "lmom":
        l1, l2, _, n = sample_lmoments(yu)
        t = np.nansum(n * l2 / l1) / np.sum(n[np.isfinite(l2 / l1)])
        xi_hat = float(np.clip(2.0 - 1.0 / t, *xi_bounds))
        sigma = gpd_sigma_fixed_xi(y, xi_hat, method="lmom", min_excesses=min_excesses)
    elif method == "ml":

        def profile(xi: float) -> float:
            s = gpd_sigma_fixed_xi(yu, xi, method="ml", min_excesses=min_excesses)
            return float(np.nansum(gpd_loglik(yu, s, xi)))

        xi_hat = _golden_max(profile, xi_bounds[0], xi_bounds[1], tol)
        sigma = gpd_sigma_fixed_xi(y, xi_hat, method="ml", min_excesses=min_excesses)
    else:
        raise ValueError(f"method must be 'lmom' or 'ml': {method!r}")
    return {
        "xi": xi_hat,
        "sigma": sigma,
        "n_pixels": int(use.sum()),
        "at_bound": bool(min(xi_hat - xi_bounds[0], xi_bounds[1] - xi_hat) < 10 * tol),
    }


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance (km) on a sphere of radius 6371 km; inputs in degrees, broadcast."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def fit_local_xi(
    excess: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    radius_km: float = 500.0,
    source_mask: np.ndarray | None = None,
    target_mask: np.ndarray | None = None,
    xi_bounds: tuple[float, float] = (-0.5, 0.5),
    min_excesses: int = 20,
    min_pixels: int = 100,
    chunk: int = 512,
) -> dict[str, np.ndarray]:
    """
    Spatially smooth GPD shape by region of influence (Burn, 1990): at each
    target pixel, the regional L-moment shape of fit_common_xi using the
    source pixels within radius_km (L-CV t = l2 / l1 averaged with weights
    n, xi = 2 - 1 / t).

    Parameters
    ----------
    excess : numpy.ndarray
        Excesses (n, ny, nx) over each pixel's threshold, NaN-padded.
    lat, lon : numpy.ndarray
        1-D coordinates (degrees) of the grid (ny,), (nx,).
    radius_km : float, default=500
        Radius of the region of influence.
    source_mask : numpy.ndarray of bool, optional
        (ny, nx) pixels that contribute (e.g. land with the threshold in the
        tail). Default: all pixels with >= min_excesses excesses.
    target_mask : numpy.ndarray of bool, optional
        (ny, nx) pixels where xi is computed. Default: the sources' bounding
        box widened by radius_km.
    min_pixels : int, default=100
        Fewer source pixels in the radius -> NaN.

    Returns
    -------
    dict
        "xi" (ny, nx; NaN outside the targets or with too few sources),
        "n_sources" (ny, nx), "l1" (ny, nx, mean excess per pixel).
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    l1, l2, _, n = sample_lmoments(np.asarray(excess, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        t = l2 / l1
    src = np.isfinite(t) & (n >= min_excesses)
    if source_mask is not None:
        src &= np.asarray(source_mask, bool)
    if not src.any():
        raise ValueError("no source pixel.")
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    s_lat, s_lon, s_w, s_t = lat2[src], lon2[src], n[src], t[src]

    if target_mask is None:
        dlat = radius_km / 111.2
        dlon = radius_km / (111.2 * max(np.cos(np.radians(np.abs(s_lat).max())), 0.1))
        target_mask = ((lat2 >= s_lat.min() - dlat) & (lat2 <= s_lat.max() + dlat)
                       & (lon2 >= s_lon.min() - dlon) & (lon2 <= s_lon.max() + dlon))
    tj, ti = np.nonzero(np.asarray(target_mask, bool))
    tbar = np.full(tj.size, np.nan)
    count = np.zeros(tj.size, np.int64)
    wt = s_w * s_t
    for a in range(0, tj.size, chunk):
        b = slice(a, a + chunk)
        near = haversine_km(lat[tj[b], None], lon[ti[b], None], s_lat[None], s_lon[None]) <= radius_km
        nf = near.astype(float)
        count[b] = near.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            tbar[b] = (nf @ wt) / (nf @ s_w)
    xi_t = np.where(count >= min_pixels, np.clip(2.0 - 1.0 / tbar, *xi_bounds), np.nan)
    xi = np.full(lat2.shape, np.nan)
    nsrc = np.zeros(lat2.shape, np.int64)
    xi[tj, ti] = xi_t
    nsrc[tj, ti] = count
    return {"xi": xi, "n_sources": nsrc, "l1": l1}


def season_bootstrap_indices(n_seasons: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """(n_boot, n_seasons) season indices drawn with replacement."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_seasons, size=(n_boot, n_seasons))


def pooled_top(season_peaks: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """
    K+1 largest peaks of the seasons idx (repeats allowed).

    season_peaks is (n_seasons, m, ...): the m largest independent peaks of
    each season and pixel (descending, NaN-padded).
    """
    sp = np.asarray(season_peaks, dtype=float)
    pool = sp[np.asarray(idx)].reshape((-1,) + sp.shape[2:])
    return update_top_k(None, pool, k + 1)


def season_peaks_saturated(season_peaks: np.ndarray, u) -> np.ndarray:
    """
    True where some season has all its m stored peaks >= u: the pooled top-K
    may be missing peaks of that season (store more peaks per season).
    """
    sp = np.asarray(season_peaks, dtype=float)
    with np.errstate(invalid="ignore"):
        return (sp[:, -1] >= np.asarray(u, dtype=float)).any(axis=0)


def _gpd_from_seasons(season_peaks, idx, k, xi, sigma_method, min_excesses):
    top = pooled_top(season_peaks, idx, k)
    u, exc, n_exc = threshold_excesses(top)
    sigma = gpd_sigma_fixed_xi(exc, xi, method=sigma_method, min_excesses=min_excesses)
    return u, sigma, n_exc / float(len(idx))


def bootstrap_gpd_levels(
    season_peaks: np.ndarray,
    k: int,
    lam: Sequence[float],
    xi: float,
    n_boot: int = 1000,
    seed: int = 0,
    quantiles: tuple[float, float] = (0.05, 0.95),
    sigma_method: str = "ml",
    min_excesses: int = 20,
) -> dict[str, np.ndarray]:
    """
    Season-bootstrap interval of the rainfall reached lam times per season
    (GPD with fixed xi; threshold and scale refitted in every replicate).

    The same resampled seasons are used for every pixel, which keeps the
    spatial and inter-annual dependence. xi is held fixed: its uncertainty is
    not propagated (it is small for a national xi; see bootstrap_common_xi).

    Returns
    -------
    dict
        "central" (n_lam, ...) from the original seasons, "lo", "hi"
        (quantiles of the replicates), "saturated" (pixels where m peaks per
        season may be too few).
    """
    sp = np.asarray(season_peaks, dtype=float)
    n = sp.shape[0]
    lam_a = np.asarray(lam, dtype=float).reshape((-1,) + (1,) * (sp.ndim - 2))

    def levels(idx):
        u, s, rate = _gpd_from_seasons(sp, idx, k, xi, sigma_method, min_excesses)
        return gpd_level(lam_a, u, s, xi, rate).astype(np.float32), u

    central, u0 = levels(np.arange(n))
    reps = np.stack([levels(i)[0] for i in season_bootstrap_indices(n, n_boot, seed)])
    with np.errstate(invalid="ignore"):
        lo, hi = np.nanquantile(reps, quantiles, axis=0)
    return {"central": central, "lo": lo, "hi": hi, "saturated": season_peaks_saturated(sp, u0)}


def bootstrap_common_xi(
    season_peaks_by_region: dict[str, np.ndarray],
    k: int,
    n_boot: int = 1000,
    seed: int = 0,
    quantiles: tuple[float, float] = (0.05, 0.95),
    method: str = "lmom",
    xi_bounds: tuple[float, float] = (-0.5, 0.5),
    tol: float = 1e-3,
    min_excesses: int = 20,
) -> dict[str, dict[str, float | np.ndarray]]:
    """
    Common xi of each region (fit_common_xi) and its season-bootstrap
    interval, with the same resampled seasons in every region (spec F1,
    section 5).

    Parameters
    ----------
    season_peaks_by_region : dict
        Region name -> (n_seasons, m, n_pixels) peaks per season (all regions
        with the same seasons, in the same order).

    Returns
    -------
    dict
        Region -> {"xi", "lo", "hi", "replicates"}.
    """
    arrays = {r: np.asarray(a, dtype=float) for r, a in season_peaks_by_region.items()}
    ns = {a.shape[0] for a in arrays.values()}
    if len(ns) != 1:
        raise ValueError("all regions need the same seasons.")
    n = ns.pop()
    idx_all = season_bootstrap_indices(n, n_boot, seed)

    def xi_of(a, idx):
        _, exc, _ = threshold_excesses(pooled_top(a, idx, k))
        return fit_common_xi(exc, method, xi_bounds, tol, min_excesses)["xi"]

    out = {}
    for r, a in arrays.items():
        reps = np.array([xi_of(a, idx) for idx in idx_all])
        lo, hi = np.quantile(reps, quantiles)
        out[r] = {"xi": xi_of(a, np.arange(n)), "lo": float(lo), "hi": float(hi), "replicates": reps}
    return out
