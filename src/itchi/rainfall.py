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

H_P is continuous. The rarity cuts are nodes of a ramp, not classes:

    rarity score z per axis, linear in log(lambda) between the nodes
        lambda = 10 (~P75 of 6 h)  -> z = 0   (common rain below: z = 0)
        lambda = 3  (~P95, R 1/3)  -> z = 1
        lambda = ln 2  (T 2 years) -> z = 2
        lambda = 0.105 (T 10)      -> z = 3
        lambda = 0.041 (T 25)      -> z = 4   (saturation)

Axis 1 (recent rain) z1 = max(z(lambda_6(P6)), z(lambda_24(R24))); axis 2
(antecedent rain) z2 = z(lambda_72(A72)). Combined score

    S = min(4, max(z1, z2) + clip(min(z1, z2) - s0, 0, 1)),

with s0 = 0 (rule "a": the +1 enters while the weaker axis goes from P75 to
P95) or s0 = 1 (rule "b": from P95 to T 2). At the nodes S reproduces the
level matrix of the F1 decisions (level - 1); between them it is continuous
and non-decreasing in both rainfalls. H_P = S / 4 by default, or a
piecewise-linear function of S (hp_nodes). Rain alone can take H_P to 1,
whatever the wind: the union with H_W keeps that.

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
LAMBDA_T25: float = -math.log(1.0 - 1.0 / 25.0)   # T = 25 years -> 0.0408
RARITY_NODES: tuple[float, ...] = (10.0, 3.0, LAMBDA_T2, LAMBDA_T10, LAMBDA_T25)
RARITY_CUTS: tuple[float, ...] = RARITY_NODES[:4]   # discrete classes (catalog diagnostics)
WET_MM: float = 1.0
BUMP_START: dict[str, float] = {"a": 0.0, "b": 1.0}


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
    # xarray.Dataset is also a Mapping: test for it first
    if not (hasattr(curves, "data_vars") and hasattr(curves, "sel")):
        if not isinstance(curves, Mapping):
            raise TypeError("curves must be a mapping {duration_h: {...}} or an xarray.Dataset.")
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
# Rarity score and H_P
# ============================================================


def _check_cuts(cuts: Sequence[float]) -> np.ndarray:
    c = np.asarray(cuts, dtype=float)
    if c.ndim != 1 or np.any(np.diff(c) >= 0) or np.any(c <= 0):
        raise ValueError("cuts must be positive and strictly decreasing (events per season).")
    return c


def rarity_class(lam, cuts: Sequence[float] = RARITY_CUTS) -> np.ndarray:
    """
    Discrete class 0..len(cuts): number of cuts with lambda <= cut. NaN and
    inf (missing or common rain) -> class 0. Not used by H_P (continuous);
    kept for catalog diagnostics and tables.
    """
    c = _check_cuts(cuts)
    lam = np.asarray(lam, dtype=float)
    out = np.zeros(lam.shape, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        for cut in c:
            out += (lam <= cut).astype(np.int8)
    return out


def rarity_score(lam, nodes: Sequence[float] = RARITY_NODES) -> np.ndarray:
    """
    Continuous rarity z in [0, len(nodes) - 1], linear in log(lambda) between
    the nodes (z = k at nodes[k]). More common than the first node, NaN or
    inf -> 0; rarer than the last node -> len(nodes) - 1.
    """
    c = _check_cuts(nodes)
    lam = np.asarray(lam, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = -np.log(lam)                                   # increases with rarity
    z = np.interp(np.where(np.isnan(q), -np.inf, q), -np.log(c), np.arange(c.size, dtype=float))
    return np.where(np.isfinite(lam) | (lam == 0), z, 0.0)


def combine_scores(z1, z2, rule: str = "a", z_max: float = len(RARITY_NODES) - 1) -> np.ndarray:
    """
    S = min(z_max, max(z1, z2) + clip(min(z1, z2) - s0, 0, 1)), s0 = 0 for
    rule "a" and 1 for rule "b": the +1 of the level matrix, entered
    continuously by the weaker axis. Continuous and non-decreasing in both.
    """
    if rule not in BUMP_START:
        raise ValueError(f"rule must be one of {sorted(BUMP_START)}: {rule!r}")
    z1, z2 = np.asarray(z1, dtype=float), np.asarray(z2, dtype=float)
    bump = np.clip(np.minimum(z1, z2) - BUMP_START[rule], 0.0, 1.0)
    return np.minimum(z_max, np.maximum(z1, z2) + bump)


def hp_from_score(score, hp_nodes: Sequence[tuple[float, float]] | None = None,
                  z_max: float = len(RARITY_NODES) - 1) -> np.ndarray:
    """
    H_P from the combined score S: S / z_max by default, or linear
    interpolation through hp_nodes ((S_k, H_k), increasing in both, from
    (0, 0) to (z_max, 1)) to anchor rarity against the wind scale.
    """
    score = np.asarray(score, dtype=float)
    if hp_nodes is None:
        return np.clip(score / z_max, 0.0, 1.0)
    sk, hk = (np.asarray(v, dtype=float) for v in zip(*hp_nodes, strict=True))
    if np.any(np.diff(sk) <= 0) or np.any(np.diff(hk) < 0) or hk.min() < 0 or hk.max() > 1:
        raise ValueError("hp_nodes must increase in S and be non-decreasing in [0, 1].")
    return np.interp(score, sk, hk)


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
    nodes: Sequence[float] = RARITY_NODES,
    hp_nodes: Sequence[tuple[float, float]] | None = None,
    wet: float = WET_MM,
) -> dict[str, Any]:
    """
    Continuous H_P of ITCHI v1.0 at each pixel and time.

    Parameters
    ----------
    p6, r24, a72 : array_like or xarray.DataArray
        Rainfall in (t - 6 h, t], (t - 24 h, t] and the antecedent window
        (default (t - 78 h, t - 6 h]); same grid as the curves. A72 uses the
        72-h curve: the rarity of a 72-h sum does not depend on where it ends.
    curves : mapping or xarray.Dataset
        See curve_for_duration.
    rule : {"a", "b"}
        Entry of the +1 (combine_scores).
    nodes : sequence of float
        Rarity nodes (events per season), decreasing; default P75, P95, T2,
        T10, T25.
    hp_nodes : sequence of (S, H) or None
        See hp_from_score.

    Returns
    -------
    dict
        lam6, lam24, lam72, z_recent, z_antecedent, score, hp. NaN rainfall
        gives z = 0 on that axis (e.g. the first 78 h of a season for A72).
    """
    z_max = float(len(nodes) - 1)
    lam6 = exceedance_rate(p6, 6, curves, wet)
    lam24 = exceedance_rate(r24, 24, curves, wet)
    lam72 = exceedance_rate(a72, 72, curves, wet)
    z1 = np.maximum(rarity_score(lam6, nodes), rarity_score(lam24, nodes))
    z2 = rarity_score(lam72, nodes)
    score = combine_scores(z1, z2, rule, z_max)
    hp = hp_from_score(score, hp_nodes, z_max)
    out = {"lam6": lam6, "lam24": lam24, "lam72": lam72, "z_recent": z1,
           "z_antecedent": z2, "score": score, "hp": hp}
    return {k: _like(p6, np.asarray(v), k) for k, v in out.items()}
