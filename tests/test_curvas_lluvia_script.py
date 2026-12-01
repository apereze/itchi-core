"""
Tests for the NumPy core of scripts/curvas_lluvia.py (no NetCDF files).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from itchi.rainfall import empirical_rate
from itchi.return_periods import (
    count_on_levels,
    default_rate_levels,
    threshold_excesses,
    update_top_k,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "curvas_lluvia.py"
_spec = importlib.util.spec_from_file_location("curvas_lluvia", SCRIPT)
cl = importlib.util.module_from_spec(_spec)
sys.modules["curvas_lluvia"] = cl
_spec.loader.exec_module(cl)


def _synthetic(seed=0, ny=6, nx=7, xi=0.12, n_seasons=26, k=78):
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(5, 20, (ny, nx))
    peaks = []
    for _ in range(n_seasons):
        n_ev = rng.poisson(12, (ny, nx))
        m = n_ev.max()
        v = rng.random((m, ny, nx))
        x = 5 + sigma / xi * (v ** (-xi) - 1)
        x[np.arange(m)[:, None, None] >= n_ev] = np.nan
        peaks.append(x)
    peaks = np.concatenate(peaks)
    top = update_top_k(None, peaks, k + 1)
    u, _, n_exc = threshold_excesses(top)
    return peaks, top, u, n_exc / n_seasons


def test_curva_duracion_and_diagnostics() -> None:
    peaks, top, u, rate = _synthetic()
    mask = np.ones(u.shape, bool)
    c = cl.curva_duracion(top, u, rate, np.ones(u.shape, int), mask)
    assert abs(c["xi_national"] - 0.12) < 0.06 and np.isfinite(c["sigma"]).all()
    assert np.all(c["xi"] == c["xi_national"])                              # sin radio: forma única
    levels = default_rate_levels()
    lr = count_on_levels(peaks, levels) / 26.0
    dev = cl.ajuste_en_u(levels, lr, u, c["sigma"], c["xi"], rate)
    assert np.nanmedian(dev) < 0.1
    x10 = cl.nivel_empirico(10.0, levels, lr, u, rate)
    assert np.all((x10 > 1) & (x10 < u))
    np.testing.assert_allclose(empirical_rate(x10, levels, lr, u, rate), 10.0, rtol=1e-6)
    assert np.isnan(cl.nivel_empirico(2.0, levels, lr, u, rate)).all()      # lambda < rate: GPD


def test_curva_duracion_local_xi_follows_regions() -> None:
    """Region of influence: each half recovers its own shape; sigma uses the local shape."""
    rng = np.random.default_rng(1)
    lat = np.arange(15.0, 25.0, 0.25)
    lon = np.arange(-110.0, -90.0, 0.25)
    xi_true = np.where(lon[None, :] < -100, 0.05, 0.30) * np.ones((lat.size, 1))
    sig = rng.uniform(5, 20, xi_true.shape)
    v = rng.random((79,) + xi_true.shape)
    top = np.sort(5 + sig / xi_true * (v ** (-xi_true) - 1), axis=0)[::-1]
    u, _, n_exc = cl.threshold_excesses(top)
    mask = np.ones(u.shape, bool)
    c = cl.curva_duracion(top, u, n_exc / 26.0, np.ones(u.shape, int), mask, lat=lat, lon=lon,
                          radius_km=300.0, min_pixels=50)
    west, east = c["xi"][:, lon < -106], c["xi"][:, lon > -94]
    assert abs(np.median(west) - 0.05) < 0.03 and abs(np.median(east) - 0.30) < 0.04
    assert np.median(east) > c["xi_national"] > np.median(west)
    np.testing.assert_allclose(c["sigma"], cl.gpd_sigma_fixed_xi(top[:-1] - u, c["xi"], method="lmom"),
                               rtol=1e-12)
