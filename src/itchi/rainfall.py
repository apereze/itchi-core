"""
Rainfall hazard H_P from local exceedance rates (ITCHI v1.0, F1).

Every rainfall amount x of duration d (6, 24, 72 h) at a pixel is expressed by
one internal scale, the exceedance rate

    lambda(x) = expected number of independent events per season (May-November)
                with rainfall >= x at that pixel and duration,

so that classes defined in recurrence intervals R (peaks series) and in return
periods T (seasonal maxima) are cut on the same curve (Poisson events,
Langbein, 1949):

    R = 1 / lambda,    T = 1 / (1 - exp(-lambda)),    lambda = -ln(1 - 1/T).

Estimator of lambda(x) per pixel:

- x < wet (1 mm per window): common rain, lambda = inf (class 0).
- wet <= x < u: empirical rate of independent events, log(lambda) linear in x
  between stored nodes; the last node is (u, lambda_u).
- x >= u: GPD with the duration's common shape xi,
  lambda(x) = lambda_u [1 + xi (x - u) / sigma]^(-1/xi).

Classes per axis (same cuts in both, events per season):

    class 0: lambda > 10        (R < 0.1 years, below ~P75 of 6 h)
    class 1: 3 < lambda <= 10   (R 0.1-0.33 years)
    class 2: ln 2 < lambda <= 3 (R 0.33 years to T 2 years, from ~P95)
    class 3: 0.105 < lambda <= ln 2   (T 2-10 years)
    class 4: lambda <= 0.105    (T >= 10 years)

Axis 1 (recent rain) uses min(lambda_6(P6), lambda_24(R24)); axis 2
(antecedent rain) uses lambda_72(A72). Level L = min(4, max(e1, e2) + bump),
with bump = 1 if both axes are >= 2 (rule "a") or >= 3 (rule "b"). H_P is
either a step function of L or a ramp in log(lambda) inside the level.

Pure NumPy, like itchi.return_periods; xarray inputs are accepted and the
outputs of rainfall_hazard keep the coordinates of p6. Curves and rainfall
must be on the same grid.

References
----------
Langbein, W. B. (1949). Annual floods and the partial-duration flood series.
    Transactions, American Geophysical Union, 30(6), 879-881.
    https://doi.org/10.1029/TR030i006p00879
Hosking, J. R. M. and Wallis, J. R. (1997). Regional Frequency Analysis: An
    Approach Based on L-Moments. Cambridge University Press.
    https://doi.org/10.1017/CBO9780511529443
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from itchi.return_periods import gpd_rate

LAMBDA_T2: float = math.log(2.0)          # T = 2 years  -> R = 1.443 years
LAMBDA_T10: float = -math.log(0.9)        # T = 10 years -> R = 9.491 years
RARITY_CUTS: tuple[float, ...] = (10.0, 3.0, LAMBDA_T2, LAMBDA_T10)
HP_LEVELS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.7, 1.0)
WET_MM: float = 1.0
LAMBDA_FLOOR: float = 30.0                # upper rate of class 0 for the ramp
MAX_LEVEL: int = 4
BUMP_FROM: dict[str, int] = {"a": 2, "b": 3}


# ============================================================
# Conversions between lambda, R and T
# ============================================================


def lambda_from_T(T) -> np.ndarray:
    """lambda = -ln(1 - 1/T), events per season (T > 1 years)."""
    T = np.asarray(T, dtype=float)
    return -np.log1p(-1.0 / T)


def T_from_lambda(lam) -> np.ndarray:
    """T = 1 / (1 - exp(-lambda)), years (inf for lambda = 0)."""
    lam = np.asarray(lam, dtype=float)
    with np.errstate(divide="ignore"):
        return 1.0 / -np.expm1(-lam)


def lambda_from_R(R) -> np.ndarray:
    """lambda = 1 / R."""
    with np.errstate(divide="ignore"):
        return 1.0 / np.asarray(R, dtype=float)


def R_from_lambda(lam) -> np.ndarray:
    """R = 1 / lambda, years."""
    with np.errstate(divide="ignore"):
        return 1.0 / np.asarray(lam, dtype=float)


# ============================================================
# Exceedance rate
# ============================================================


def _expand(a: np.ndarray, n_lead: int) -> np.ndarray:
    """(n, *cells) -> (n, 1 x n_lead, *cells) to broadcast against x."""
    return a.reshape((a.shape[0],) + (1,) * n_lead + a.shape[1:])


def empirical_rate(x, levels, level_rates, u=None, rate_u=None) -> np.ndarray:
    """
    Empirical exceedance rate by linear interpolation of log(lambda) in x.

    Parameters
    ----------
    x : array_like
        Rainfall (mm), shape (*lead, *cells) or broadcastable to the cells.
    levels : array_like
        Node rainfall, ascending: (n,) common to every pixel (fast path) or
        (n, *cells) per pixel (NaN nodes last).
    level_rates : array_like
        (n, *cells) events per season with peak >= each level.
    u, rate_u : array_like, optional
        GPD threshold and its rate per pixel. Nodes at or above u are replaced
        by the node (u, rate_u), so the curve meets the GPD at u.

    Returns
    -------
    numpy.ndarray
        lambda(x). inf below the first node (more common than any node),
        NaN at or above u (or above the last node without u): GPD domain.
    """
    x = np.asarray(x, dtype=float)
    rt = np.asarray(level_rates, dtype=float)
    lv = np.asarray(levels, dtype=float)
    n = rt.shape[0]
    n_cell_dims = rt.ndim - 1
    if x.ndim < n_cell_dims:
        x = np.broadcast_to(x, rt.shape[1:])
    n_lead = x.ndim - n_cell_dims
    rt_e = _expand(rt, n_lead)

    if lv.ndim == 1:
        if lv.size != n:
            raise ValueError("levels and level_rates disagree in length.")
        cnt = np.searchsorted(lv, x, side="right")             # nodes <= x
        lo = np.clip(cnt - 1, 0, n - 1)
        hi = np.clip(cnt, 0, n - 1)
        l_lo, l_hi = lv[lo], lv[hi]
    else:
        lv_e = _expand(lv, n_lead)
        with np.errstate(invalid="ignore"):
            cnt = (lv_e <= x[None]).sum(axis=0)
        lo = np.clip(cnt - 1, 0, n - 1)
        hi = np.clip(cnt, 0, n - 1)
        l_lo = np.take_along_axis(lv_e, lo[None], axis=0)[0]
        l_hi = np.take_along_axis(lv_e, hi[None], axis=0)[0]
    r_lo = np.take_along_axis(rt_e, lo[None], axis=0)[0]
    r_hi = np.take_along_axis(rt_e, hi[None], axis=0)[0]
    n_valid = (np.isfinite(lv) & np.isfinite(rt) if lv.ndim > 1 else np.isfinite(rt)).sum(axis=0)
    beyond = cnt >= n_valid                                    # above the last valid node

    if u is not None:
        u = np.asarray(u, dtype=float)
        rate_u = np.asarray(rate_u, dtype=float)
        top = beyond | ~np.isfinite(l_hi) | (l_hi >= u)        # next node is u
        l_hi = np.where(top, u, l_hi)
        r_hi = np.where(top, rate_u, r_hi)
        r_lo = np.maximum(r_lo, r_hi)                          # monotone at the junction
        beyond = x >= u
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.clip((x - l_lo) / (l_hi - l_lo), 0.0, 1.0)
        lam = np.exp(np.log(r_lo) + w * (np.log(r_hi) - np.log(r_lo)))
    lam = np.where(cnt == 0, np.inf, lam)
    lam = np.where(beyond, np.nan, lam)
    return np.where(np.isfinite(x), lam, np.nan)


def curve_for_duration(curves: Any, duration_h: int) -> dict[str, np.ndarray]:
    """
    Curve parameters of one duration as NumPy arrays.

    curves is either a mapping {duration_h: {"u", "rate", "sigma", "xi",
    optional "levels", "level_rates"}} or an xarray Dataset written by
    scripts/curvas_lluvia.py (variables gpd_u, gpd_rate, gpd_sigma, gpd_xi and
    either level_rate on the coordinate level or per-pixel node_level and
    node_rate).
    """
    if isinstance(curves, Mapping):
        c = curves[duration_h]
        return {k: np.asarray(v, dtype=float) for k, v in c.items()}
    ds = curves.sel(duration=duration_h)
    out = {
        "u": ds["gpd_u"].values, "rate": ds["gpd_rate"].values,
        "sigma": ds["gpd_sigma"].values, "xi": ds["gpd_xi"].values,
    }
    if "level_rate" in ds:
        out["levels"] = ds["level"].values
        out["level_rates"] = ds["level_rate"].transpose("level", ...).values
    elif "node_level" in ds:
        out["levels"] = ds["node_level"].transpose("node", ...).values
        out["level_rates"] = ds["node_rate"].transpose("node", ...).values
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def exceedance_rate(x, duration_h: int, curves: Any, wet: float = WET_MM) -> np.ndarray:
    """
    lambda(x), events per season with rainfall >= x, at each pixel.

    x < wet -> inf (common rain); wet <= x < u -> empirical nodes (NaN if
    the curve has none); x >= u -> GPD. NaN rainfall or parameters -> NaN.

    Parameters
    ----------
    x : array_like
        Rainfall of duration duration_h (mm), (*lead, *cells).
    duration_h : int
        6, 24 or 72.
    curves : mapping or xarray.Dataset
        See curve_for_duration.
    wet : float, default=1.0
        Wet threshold (mm per window), the same used to define events.
    """
    c = curve_for_duration(curves, duration_h)
    x = np.asarray(x, dtype=float)
    lam = gpd_rate(x, c["u"], c["sigma"], c["xi"], c["rate"])
    if "levels" in c:
        lam_emp = empirical_rate(x, c["levels"], c["level_rates"], c["u"], c["rate"])
        with np.errstate(invalid="ignore"):
            below = x < c["u"]
        lam = np.where(below, lam_emp, lam)
    with np.errstate(invalid="ignore"):
        lam = np.where(x < wet, np.inf, lam)
    return np.where(np.isfinite(x), lam, np.nan)


# ============================================================
# Classes, levels and H_P
# ============================================================


def _check_cuts(cuts: Sequence[float]) -> np.ndarray:
    c = np.asarray(cuts, dtype=float)
    if c.ndim != 1 or np.any(np.diff(c) >= 0) or np.any(c <= 0):
        raise ValueError("cuts must be positive and strictly decreasing (events per season).")
    return c


def rarity_class(lam, cuts: Sequence[float] = RARITY_CUTS) -> np.ndarray:
    """
    Class 0..len(cuts): number of cuts with lambda <= cut. NaN and inf
    (missing or common rain) -> class 0.
    """
    c = _check_cuts(cuts)
    lam = np.asarray(lam, dtype=float)
    out = np.zeros(lam.shape, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        for cut in c:
            out += (lam <= cut).astype(np.int8)
    return out


def class_position(lam, cls=None, cuts: Sequence[float] = RARITY_CUTS,
                   lam_floor: float = LAMBDA_FLOOR) -> np.ndarray:
    """
    Position of log(lambda) inside its class, in [0, 1): 0 at the common edge
    (class 0: lam_floor), 1 at the rare edge. Last class -> 0; NaN or inf -> 0.
    """
    c = _check_cuts(cuts)
    if lam_floor <= c[0]:
        raise ValueError("lam_floor must be above the first cut.")
    lam = np.asarray(lam, dtype=float)
    cls = rarity_class(lam, c) if cls is None else np.asarray(cls)
    upper = np.concatenate([[lam_floor], c])          # common edge of each class
    lower = np.concatenate([c, [np.nan]])             # rare edge
    k = np.clip(cls, 0, c.size).astype(int)
    b_hi, b_lo = np.log(upper[k]), np.log(lower[k])
    with np.errstate(invalid="ignore", divide="ignore"):
        f = (b_hi - np.log(lam)) / (b_hi - b_lo)
    f = np.clip(np.where(np.isfinite(f), f, 0.0), 0.0, 1.0 - 1e-12)
    return np.where(k >= c.size, 0.0, f)


def combine_axes(e1, e2, rule: str = "a", max_level: int = MAX_LEVEL) -> np.ndarray:
    """
    L = min(max_level, max(e1, e2) + bump), bump = 1 if both axes are >= 2
    (rule "a") or >= 3 (rule "b").
    """
    if rule not in BUMP_FROM:
        raise ValueError(f"rule must be one of {sorted(BUMP_FROM)}: {rule!r}")
    e1, e2 = np.asarray(e1), np.asarray(e2)
    th = BUMP_FROM[rule]
    bump = ((e1 >= th) & (e2 >= th)).astype(np.int8)
    return np.minimum(max_level, np.maximum(e1, e2) + bump).astype(np.int8)


def hp_from_level(level, score=None, mode: str = "step",
                  h: Sequence[float] = HP_LEVELS) -> np.ndarray:
    """
    H_P from the level L.

    Parameters
    ----------
    level : array_like
        Level L (0..len(h) - 1).
    score : array_like, optional
        max over axes of class + class_position (needed for mode "ramp").
    mode : {"step", "ramp"}
        "step": H_P = h[L]. "ramp": inside L, H_P goes linearly from h[L] to
        h[L + 1] with the position of the axis that sets the maximum; if L
        was reached by the bump (L > floor(score)) H_P = h[L], so the same
        rain is not counted twice; the top level gives h[-1].
    h : sequence of float
        Non-decreasing values in [0, 1].
    """
    h = np.asarray(h, dtype=float)
    if np.any(np.diff(h) < 0) or h.min() < 0 or h.max() > 1:
        raise ValueError("h must be non-decreasing in [0, 1].")
    top = h.size - 1
    level = np.clip(np.asarray(level).astype(int), 0, top)
    base = h[level]
    if mode == "step":
        return base
    if mode != "ramp":
        raise ValueError(f"mode must be 'step' or 'ramp': {mode!r}")
    if score is None:
        raise ValueError("mode 'ramp' needs score.")
    score = np.asarray(score, dtype=float)
    frac = np.clip(score - level, 0.0, 1.0)
    frac = np.where(np.floor(score) < level, 0.0, frac)        # bumped
    nxt = h[np.minimum(level + 1, top)]
    return np.where(level >= top, h[top], base + frac * (nxt - base))


def _like(template: Any, values: np.ndarray, name: str):
    """Wrap values as a DataArray like template (duck typing; no xarray import)."""
    if hasattr(template, "dims") and hasattr(template, "copy") and np.shape(template) == values.shape:
        return template.copy(data=values).rename(name)
    return values


def rainfall_hazard(
    p6,
    r24,
    a72,
    curves: Any,
    rule: str = "a",
    mode: str = "step",
    cuts: Sequence[float] = RARITY_CUTS,
    h: Sequence[float] = HP_LEVELS,
    wet: float = WET_MM,
    lam_floor: float = LAMBDA_FLOOR,
) -> dict[str, Any]:
    """
    H_P of ITCHI v1.0 at each pixel and time.

    Parameters
    ----------
    p6, r24, a72 : array_like or xarray.DataArray
        Rainfall in (t - 6 h, t], (t - 24 h, t] and the antecedent window
        (default (t - 78 h, t - 6 h]); same grid as the curves. A72 uses the
        72-h curve: the rarity of a 72-h sum does not depend on where it ends.
    curves : mapping or xarray.Dataset
        See curve_for_duration.
    rule : {"a", "b"}
        Bump rule of combine_axes.
    mode : {"step", "ramp"}
        See hp_from_level.

    Returns
    -------
    dict
        lam6, lam24, lam72, e1 (recent axis), e2 (antecedent axis), level, hp.
        NaN rainfall gives class 0 on that axis (e.g. the first 78 h of a
        season for A72).
    """
    if len(h) != len(cuts) + 1:
        raise ValueError("h needs one value per level (len(cuts) + 1).")
    lam6 = exceedance_rate(p6, 6, curves, wet)
    lam24 = exceedance_rate(r24, 24, curves, wet)
    lam72 = exceedance_rate(a72, 72, curves, wet)
    lam_recent = np.fmin(lam6, lam24)                          # the rarer of the two
    e1 = rarity_class(lam_recent, cuts)
    e2 = rarity_class(lam72, cuts)
    s1 = e1 + class_position(lam_recent, e1, cuts, lam_floor)
    s2 = e2 + class_position(lam72, e2, cuts, lam_floor)
    level = combine_axes(e1, e2, rule, max_level=len(cuts))
    hp = hp_from_level(level, np.maximum(s1, s2), mode, h)
    out = {"lam6": lam6, "lam24": lam24, "lam72": lam72, "e1": e1, "e2": e2,
           "level": level, "hp": hp}
    return {k: _like(p6, np.asarray(v), k) for k, v in out.items()}
