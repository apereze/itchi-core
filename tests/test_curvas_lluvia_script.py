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
    assert abs(c["xi"] - 0.12) < 0.06 and np.isfinite(c["sigma"]).all()
    levels = default_rate_levels()
    lr = count_on_levels(peaks, levels) / 26.0
    dev = cl.ajuste_en_u(levels, lr, u, c["sigma"], c["xi"], rate)
    assert np.nanmedian(dev) < 0.1
    x10 = cl.nivel_empirico(10.0, levels, lr, u, rate)
    assert np.all((x10 > 1) & (x10 < u))
    np.testing.assert_allclose(empirical_rate(x10, levels, lr, u, rate), 10.0, rtol=1e-6)
    assert np.isnan(cl.nivel_empirico(2.0, levels, lr, u, rate)).all()      # lambda < rate: GPD
