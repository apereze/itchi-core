"""
Tests for itchi.rainfall (ITCHI v1.0, F1) and the v1.0 additions to
itchi.return_periods. Numbering of the spec (section 10) in the comments.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from itchi.rainfall import (
    HP_LEVELS,
    LAMBDA_T2,
    LAMBDA_T10,
    RARITY_CUTS,
    R_from_lambda,
    T_from_lambda,
    class_position,
    combine_axes,
    empirical_rate,
    exceedance_rate,
    hp_from_level,
    lambda_from_R,
    lambda_from_T,
    rainfall_hazard,
    rarity_class,
)
from itchi.return_periods import (
    bootstrap_common_xi,
    bootstrap_gpd_levels,
    count_at_or_above,
    count_on_levels,
    default_rate_levels,
    fit_common_xi,
    gpd_level,
    gpd_loglik,
    gpd_rate,
    gpd_sigma_fixed_xi,
    pooled_top,
    threshold_excesses,
    update_top_k,
)

N_SEASONS, K = 26, 78


# ------------------------------------------------------------------ helpers


def _gpd(rng, xi, sigma, size):
    v = rng.random(size)
    return sigma / xi * (v ** (-xi) - 1.0) if abs(xi) > 1e-12 else -sigma * np.log(v)


def _season_peaks(rng, n_cells, nu=12.0, base=5.0, xi=0.1, sigma=10.0, m=15):
    """(n_seasons, m, n_cells): Poisson(nu) events per season, base + GPD peaks."""
    out = np.full((N_SEASONS, m, n_cells), np.nan)
    for s in range(N_SEASONS):
        for c in range(n_cells):
            ev = base + _gpd(rng, xi, sigma, rng.poisson(nu))
            ev = np.sort(ev)[::-1][:m]
            out[s, : ev.size, c] = ev
    return out


def _true_level(lam, nu=12.0, base=5.0, xi=0.1, sigma=10.0):
    return base + sigma / xi * ((nu / np.asarray(lam)) ** xi - 1.0)


def _curve(u=20.0, rate=3.0, sigma=8.0, xi=0.1):
    """One-pixel curve: GPD above u and empirical nodes from an exponential below."""
    levels = default_rate_levels()
    lv = levels[levels < u]
    # rates consistent with lambda(u) = rate, decaying 10 % per mm below u
    rates = rate * np.exp(0.1 * (u - lv))
    lr = np.full(levels.size, np.nan)
    lr[: lv.size] = rates
    return {
        6: {"u": u, "rate": rate, "sigma": sigma, "xi": xi, "levels": levels, "level_rates": lr},
    }


# ------------------------------------------------------------------ 1. conversions


def test_lambda_T_conversion() -> None:
    assert abs(lambda_from_T(2.0) - math.log(2.0)) < 1e-12
    assert abs(lambda_from_T(10.0) + math.log(0.9)) < 1e-12
    assert abs(LAMBDA_T2 - math.log(2.0)) < 1e-15 and abs(LAMBDA_T10 + math.log(0.9)) < 1e-15
    lam = np.geomspace(1e-3, 30.0, 200)
    # T - 1 = exp(-lambda) / (1 - exp(-lambda)): in float64 T keeps ~16 - lambda / ln 10
    # digits of lambda, so the round trip through T is exact only for moderate lambda
    rt = lambda_from_T(T_from_lambda(lam))
    np.testing.assert_allclose(rt[lam <= 5], lam[lam <= 5], rtol=1e-10)
    np.testing.assert_allclose(rt, lam, rtol=1e-4)
    np.testing.assert_allclose(lambda_from_R(R_from_lambda(lam)), lam, rtol=1e-14)
    # cuts in R quoted by the spec
    assert abs(R_from_lambda(LAMBDA_T2) - 1.4427) < 1e-4
    assert abs(R_from_lambda(LAMBDA_T10) - 9.4912) < 1e-4


# ------------------------------------------------------------------ 2. GPD -> exponential


@pytest.mark.parametrize("xi, tol", [(1e-8, 1e-6), (2e-6, 1e-4)])
def test_gpd_rate_exponential_limit(xi, tol) -> None:
    u, sigma, rate = 10.0, 7.0, 3.0
    x = np.linspace(u, u + 5 * sigma, 50)
    ref = rate * np.exp(-(x - u) / sigma)
    np.testing.assert_allclose(gpd_rate(x, u, sigma, xi, rate), ref, rtol=tol)


def test_gpd_level_inverts_rate() -> None:
    u, sigma, rate = 15.0, 9.0, 3.0
    for xi in (-0.3, 0.0, 0.25):
        lam = np.array([3.0, 1.0, LAMBDA_T2, 0.3, LAMBDA_T10, 0.01])
        x = gpd_level(lam, u, sigma, xi, rate)
        np.testing.assert_allclose(gpd_rate(x, u, sigma, xi, rate), lam, rtol=1e-10)
    assert gpd_level(3.0, u, sigma, 0.1, 78 / 26) == pytest.approx(u)   # lam = rate gives u
    assert np.isnan(gpd_level(5.0, u, sigma, 0.1, rate))               # below the threshold


# ------------------------------------------------------------------ 3-4. monotone and continuous lambda(x)


def test_exceedance_rate_monotone_and_continuous_at_u() -> None:
    curves = _curve()
    x = np.linspace(0.0, 120.0, 4001)
    lam = exceedance_rate(x, 6, curves)
    assert np.all(np.isinf(lam[x < 1.0]))
    fin = x >= 1.0
    assert np.all(np.diff(lam[fin]) <= 1e-12)
    u = curves[6]["u"]
    eps = 1e-9
    jump = abs(np.log(exceedance_rate(u - eps, 6, curves)) - np.log(exceedance_rate(u + eps, 6, curves)))
    assert jump < 1e-6


def test_empirical_rate_per_pixel_nodes_matches_common_levels() -> None:
    rng = np.random.default_rng(3)
    levels = default_rate_levels()
    rates = np.sort(rng.uniform(0.5, 40, (levels.size, 4)), axis=0)[::-1]
    x = rng.uniform(1, 300, (7, 4))
    a = empirical_rate(x, levels, rates)
    b = empirical_rate(x, np.broadcast_to(levels[:, None], rates.shape), rates)
    np.testing.assert_allclose(a, b, rtol=1e-12, equal_nan=True)


def test_synthetic_empirical_counts_agree_with_gpd_above_u() -> None:
    """Count-based rate just above u vs the fitted GPD (common xi) on known data."""
    rng = np.random.default_rng(5)
    sp = _season_peaks(rng, 200)
    peaks = sp.reshape(-1, sp.shape[-1])
    top = update_top_k(None, peaks, K + 1)
    u, exc, n_exc = threshold_excesses(top)
    fit = fit_common_xi(exc)
    rate = n_exc / N_SEASONS
    levels = default_rate_levels()
    lam_emp = count_on_levels(peaks, levels) / N_SEASONS
    j = np.searchsorted(levels, u)                        # first level >= u, per pixel
    x = levels[j]
    lam_e = np.take_along_axis(lam_emp, j[None], 0)[0]
    lam_g = gpd_rate(x, u, fit["sigma"], fit["xi"], rate)
    d = np.abs(np.log(lam_e / lam_g))
    assert np.quantile(d, 0.95) < 0.15                    # sampling noise of ~60 events


# ------------------------------------------------------------------ 5. classes


def test_rarity_class_cuts() -> None:
    cuts = np.asarray(RARITY_CUTS)
    for k, c in enumerate(cuts):
        assert rarity_class(c * (1 + 1e-9)) == k
        assert rarity_class(c) == k + 1
        assert rarity_class(c * (1 - 1e-9)) == k + 1
    assert rarity_class(np.inf) == 0 and rarity_class(np.nan) == 0 and rarity_class(0.0) == 4
    curves = _curve()
    assert exceedance_rate(0.99, 6, curves) == np.inf
    assert rarity_class(exceedance_rate(0.99, 6, curves)) == 0
    with pytest.raises(ValueError):
        rarity_class(1.0, cuts=(3.0, 10.0))


def test_class_position_edges() -> None:
    assert class_position(30.0) == pytest.approx(0.0)
    assert class_position(math.sqrt(30 * 10)) == pytest.approx(0.5)
    assert class_position(10.0 * (1 + 1e-9)) == pytest.approx(1.0, abs=1e-6)
    assert class_position(10.0) == pytest.approx(0.0)
    assert class_position(0.01) == 0.0 and class_position(np.inf) == 0.0


# ------------------------------------------------------------------ 6. matrix


MATRIX_A = np.array([
    [0, 1, 2, 3, 4],
    [1, 1, 2, 3, 4],
    [2, 2, 3, 4, 4],
    [3, 3, 4, 4, 4],
    [4, 4, 4, 4, 4],
])


def test_combine_axes_rule_a_table() -> None:
    e1, e2 = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    np.testing.assert_array_equal(combine_axes(e1, e2, "a"), MATRIX_A)


def test_combine_axes_rule_b() -> None:
    for e1, e2 in itertools.product(range(5), repeat=2):
        expected = min(4, max(e1, e2) + int(e1 >= 3 and e2 >= 3))
        assert combine_axes(e1, e2, "b") == expected
    with pytest.raises(ValueError):
        combine_axes(1, 1, "c")


# ------------------------------------------------------------------ 7. H_P


def test_hp_step_and_ramp_properties() -> None:
    lv = np.arange(5)
    hp = hp_from_level(lv)
    np.testing.assert_allclose(hp, HP_LEVELS)
    assert np.all(np.diff(hp) >= 0)
    for L in range(4):
        s = L + np.linspace(0, 1 - 1e-9, 200)
        r = hp_from_level(np.full(s.shape, L), s, mode="ramp")
        assert r[0] == pytest.approx(HP_LEVELS[L]) and r[-1] == pytest.approx(HP_LEVELS[L + 1], abs=1e-6)
        assert np.all(np.diff(r) >= 0) and np.max(np.abs(np.diff(r))) < 0.01   # continuous
        bumped = hp_from_level(np.full(s.shape, L + 1), s, mode="ramp")
        if L + 1 < 4:
            np.testing.assert_allclose(bumped, HP_LEVELS[L + 1])
    assert hp_from_level(4, 4.0, mode="ramp") == 1.0


@pytest.mark.parametrize("rule, mode", list(itertools.product("ab", ("step", "ramp"))))
def test_hp_monotone_in_both_axes(rule, mode) -> None:
    lam = np.geomspace(60.0, 0.01, 300)                     # common -> rare
    L1, L2 = np.meshgrid(lam, lam, indexing="ij")
    e1, e2 = rarity_class(L1), rarity_class(L2)
    s1 = e1 + class_position(L1, e1)
    s2 = e2 + class_position(L2, e2)
    hp = hp_from_level(combine_axes(e1, e2, rule), np.maximum(s1, s2), mode)
    assert hp.min() >= 0 and hp.max() <= 1
    assert np.all(np.diff(hp, axis=0) >= -1e-12)
    assert np.all(np.diff(hp, axis=1) >= -1e-12)


def test_rainfall_hazard_end_to_end_shapes_and_nan() -> None:
    c = _curve()[6]
    curves = {d: c for d in (6, 24, 72)}
    p6 = np.array([[0.5, 10.0, 40.0, np.nan]])
    out = rainfall_hazard(p6, p6, np.full_like(p6, np.nan), curves, mode="ramp")
    assert out["hp"].shape == p6.shape
    assert out["e2"].max() == 0                              # missing A72 -> class 0
    assert out["level"][0, 0] == 0 and out["level"][0, 3] == 0
    assert np.all(np.diff(out["hp"][0, :3]) >= 0)


# ------------------------------------------------------------------ 8. ITCHI union


def test_itchi_union_regression() -> None:
    pytest.importorskip("xarray")
    from itchi.components import compute_direct_component

    rng = np.random.default_rng(0)
    hp, hw = rng.random(1000), rng.random(1000)
    got = compute_direct_component(hw, hp)
    np.testing.assert_allclose(got, 1 - (1 - hp) * (1 - hw), atol=1e-6)


# ------------------------------------------------------------------ return_periods v1.0


def test_count_on_levels_matches_count_at_or_above() -> None:
    rng = np.random.default_rng(1)
    p = np.where(rng.random((500, 3, 4)) < 0.1, rng.gamma(0.8, 15, (500, 3, 4)), np.nan)
    lv = default_rate_levels()
    ref = count_at_or_above(p, np.broadcast_to(lv[:, None, None], (lv.size, 3, 4)))
    np.testing.assert_array_equal(count_on_levels(p, lv), ref)
    with pytest.raises(ValueError):
        count_on_levels(p, lv[::-1])


def test_gpd_sigma_fixed_xi_ml_matches_scipy() -> None:
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(2)
    for xi in (-0.3, 0.0, 0.2, 0.45):
        y = stats.genpareto.rvs(xi, scale=10, size=(80, 6), random_state=rng)
        s = gpd_sigma_fixed_xi(y, xi)
        # score equation at the solution
        np.testing.assert_allclose((y / (s + xi * y)).sum(0), 80 / (1 + xi), rtol=1e-9)
        ll = gpd_loglik(y, s, xi)
        for j in range(6):
            ref = stats.genpareto.logpdf(y[:, j], xi, scale=s[j]).sum()
            assert ll[j] == pytest.approx(ref, rel=1e-10)
            # ML: nearby scales are worse
            assert ll[j] >= gpd_loglik(y[:, j:j + 1], s[j:j + 1] * 1.01, xi)[0]
            assert ll[j] >= gpd_loglik(y[:, j:j + 1], s[j:j + 1] * 0.99, xi)[0]


def test_fit_common_xi_lmom_unbiased_ml_biased() -> None:
    """Regional L-moments recover xi; joint ML with one sigma per pixel is biased low."""
    rng = np.random.default_rng(4)
    xi_true = 0.15
    lm, ml = [], []
    for _ in range(8):
        sig = rng.uniform(5, 30, 400)
        y = _gpd(rng, xi_true, sig, (78, 400))
        lm.append(fit_common_xi(y, "lmom")["xi"])
        ml.append(fit_common_xi(y, "ml", tol=1e-4)["xi"])
    assert abs(np.mean(lm) - xi_true) < 0.008
    assert -0.025 < np.mean(ml) - xi_true < -0.005


def test_bootstrap_common_xi_shared_seasons() -> None:
    rng = np.random.default_rng(6)
    regions = {"yuc": _season_peaks(rng, 30, xi=0.1), "bc": _season_peaks(rng, 30, xi=0.1)}
    res = bootstrap_common_xi(regions, K, n_boot=40, seed=1)
    for r in res.values():
        assert r["lo"] <= r["xi"] <= r["hi"] and r["replicates"].shape == (40,)
    with pytest.raises(ValueError):
        bootstrap_common_xi({"a": regions["yuc"], "b": regions["bc"][:20]}, K, n_boot=2)


# ------------------------------------------------------------------ 9. end to end with bootstrap


def test_bootstrap_cut_levels_coverage() -> None:
    """Known GPD, 26 seasons: the 90 % season-bootstrap interval covers the true cuts."""
    rng = np.random.default_rng(7)
    n_cells = 150
    sp = _season_peaks(rng, n_cells, xi=0.1)
    lam = np.array([3.0, LAMBDA_T2, LAMBDA_T10])
    res = bootstrap_gpd_levels(sp, K, lam, xi=0.1, n_boot=300, seed=2)
    truth = _true_level(lam)[:, None]
    covered = (res["lo"] <= truth) & (truth <= res["hi"])
    assert not res["saturated"].any()
    for i in range(lam.size):
        assert 0.75 <= covered[i].mean() <= 0.98, (lam[i], covered[i].mean())
    # central fit close to the truth on average
    np.testing.assert_allclose(np.median(res["central"], axis=1), truth[:, 0], rtol=0.05)


def test_pooled_top_repeats_seasons() -> None:
    sp = np.full((3, 2, 1), np.nan)
    sp[:, 0, 0] = [10, 20, 30]
    sp[:, 1, 0] = [1, 2, 3]
    top = pooled_top(sp, np.array([2, 2, 0]), k=3)
    np.testing.assert_array_equal(top[:, 0], [30, 30, 10, 3])
