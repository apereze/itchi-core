"""
Tests for the v1.0 rainfall hazard in itchi.cases (precipitation.method =
"return_period") on the synthetic case of test_cases.py, with synthetic rarity
curves built in memory.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from test_cases import _synthetic_case

from itchi import cases as cv
from itchi.config import load_config, load_default_config, merge_config, rain_settings_from_config
from itchi.rainfall import rainfall_hazard
from itchi.return_periods import default_rate_levels


def _curves(lat, lon) -> xr.Dataset:
    levels = default_rate_levels()
    durs = [6, 24, 72]
    shape = (lat.size, lon.size)
    u = np.stack([np.full(shape, 20.0 * k) for k in (1, 1.5, 2.5)])
    lr = np.stack([np.where(levels[:, None, None] < u[i], 3.0 * np.exp(0.08 * (u[i] - levels[:, None, None])), np.nan)
                   for i in range(3)])
    return xr.Dataset(
        {
            "gpd_u": (("duration", "lat", "lon"), u),
            "gpd_rate": (("duration", "lat", "lon"), np.full(u.shape, 3.0)),
            "gpd_sigma": (("duration", "lat", "lon"), u / 2.0),
            "gpd_xi": (("duration", "lat", "lon"), np.full(u.shape, 0.1)),
            "level_rate": (("duration", "level", "lat", "lon"), lr),
        },
        coords={"duration": durs, "level": levels, "lat": lat, "lon": lon},
    )


def test_rain_settings_from_config(tmp_path) -> None:
    assert rain_settings_from_config(load_default_config()) is None
    overlay = tmp_path / "v10.yaml"
    overlay.write_text('precipitation:\n  method: "return_period"\n  return_period:\n    rule: "b"\n', encoding="utf-8")
    r = rain_settings_from_config(merge_config(load_default_config(), load_config(overlay)))
    assert r["rule"] == "b" and r["hp_nodes"] is None and r["curves"].endswith(".nc")
    bad = merge_config(load_default_config(), {"precipitation": {"method": "otro"}})
    with pytest.raises(ValueError):
        rain_settings_from_config(bad)


def test_repo_overlay_v10() -> None:
    cfg = cv.CaseConfig(experiments={"v03": None, "v10": "configs/experiments/v10_rp.yaml"})
    rain = cv.experiment_rain(cfg)
    assert list(rain) == ["v10"] and rain["v10"]["rule"] == "a"


def test_compute_case_fields_with_return_period(tmp_path) -> None:
    track, p6, r24, a72, q6, q24, q72, _ = _synthetic_case()
    overlay = tmp_path / "v10.yaml"
    overlay.write_text('precipitation:\n  method: "return_period"\n', encoding="utf-8")
    cfg = cv.CaseConfig(experiments={"v03": None, "v10": str(overlay)})
    curves = _curves(p6["lat"].values, p6["lon"].values)
    rain_rp = {tag: {**r, "curves": curves} for tag, r in cv.experiment_rain(cfg).items()}
    ds = cv.compute_case_fields(track, p6, r24, a72, q6, q24, q72, cv.experiment_settings(cfg), verbose=False,
                                rain_rp=rain_rp)

    hp10 = ds["H_P_cont"].sel(exp="v10").values
    ref = rainfall_hazard(p6.values, r24.values, a72.values, curves)["hp"]
    np.testing.assert_allclose(hp10, ref, atol=1e-6)
    assert hp10.min() >= 0 and hp10.max() <= 1 and hp10.max() > 0.5     # the rain band is rare
    assert not np.allclose(hp10, ds["H_P_cont"].sel(exp="v03").values)
    for e in ("v03", "v10"):
        it = ds["ITCHI"].sel(exp=e).values
        assert np.nanmin(it) >= 0 and np.nanmax(it) <= 1
    # wind is the same in both experiments
    np.testing.assert_allclose(ds["H_W"].sel(exp="v10").values, ds["H_W"].sel(exp="v03").values)


def test_read_rain_curves_regrids(tmp_path) -> None:
    lat, lon = np.arange(15.0, 25.0, 0.1), np.arange(-105.0, -95.0, 0.1)
    path = tmp_path / "curvas.nc"
    _curves(lat, lon).to_netcdf(path)
    template = xr.DataArray(np.zeros((20, 30)), dims=("lat", "lon"),
                            coords={"lat": lat[10:30], "lon": lon[5:35]})
    sub = cv.read_rain_curves(path, template)
    assert sub["gpd_u"].shape == (3, 20, 30) and sub["level_rate"].shape[1:] == (56, 20, 30)
    with pytest.raises(FileNotFoundError):
        cv.read_rain_curves(tmp_path / "no.nc", template)


def test_post_track_extension(tmp_path) -> None:
    """72 h after the last position: w * H_P inside the footprint of the last 24 h, 0 elsewhere."""
    import pandas as pd

    from itchi import municipal as mu

    track, p6, r24, a72, q6, q24, q72, pix = _synthetic_case()
    ds = cv.compute_case_fields(track, p6, r24, a72, q6, q24, q72, cv.experiment_settings(), verbose=False)
    t_last = pd.Timestamp(track["time"].max())
    t_all = pd.DatetimeIndex(ds["time_all"].values)
    out = cv.add_post_track_extension(ds, True, hours=72.0, footprint_h=24.0)
    ext, flat = out["ITCHI_ext"].values[0], out["ITCHI_ext_flat"].values[0]
    hp = np.nan_to_num(ds["H_P_cont"].values[0])

    recent = pd.DatetimeIndex(ds["time"].values) >= t_last - pd.Timedelta(hours=24)
    region = (ds["M_direct"].values[recent] | ds["M_indirect"].values[recent]).astype(bool).any(axis=0)
    dt = (t_all - t_last) / pd.Timedelta(hours=1)
    for k, h in enumerate(dt):
        if h <= 0:
            assert not ext[k].any() and not flat[k].any()
        else:
            np.testing.assert_allclose(flat[k], hp[k] * region, atol=1e-6)
            np.testing.assert_allclose(ext[k], hp[k] * region * (1 - h / 72.0), atol=1e-6)
    assert not ext[:, ~region].any()
    assert out.attrs["ext_applies"] == 1

    none = cv.add_post_track_extension(ds, False)
    assert not none["ITCHI_ext"].values.any() and none.attrs["ext_applies"] == 0

    # ends_near_land: last record over the synthetic land vs 2000 km away
    lat, lon = p6["lat"].values, p6["lon"].values
    land = mu.land_mask(pix, (lat.size, lon.size))
    lon2d, lat2d = np.meshgrid(lon, lat)
    assert cv.ends_near_land(track, lat2d[land], lon2d[land], 200.0)
    far = track.copy()
    far.loc[far.index[-1], "lat"] = 40.0
    assert not cv.ends_near_land(far, lat2d[land], lon2d[land], 200.0)

def test_attribution_memory() -> None:
    """Cells that left the region less than 24 h ago get H_P (rain only); the current region and older cells get 0."""
    import pandas as pd

    t = pd.date_range("2013-09-16", periods=6, freq="6h")
    lat, lon = np.array([17.0]), np.array([-101.0, -100.0, -99.0])
    m_dir = np.zeros((6, 1, 3), np.int8)
    m_dir[0, 0, 0] = 1        # cell 0: inside only at t0
    m_dir[:, 0, 1] = 1        # cell 1: always inside
    ds = xr.Dataset(
        {"M_direct": (("time", "lat", "lon"), m_dir), "M_indirect": (("time", "lat", "lon"), np.zeros_like(m_dir)),
         "H_P_cont": (("exp", "time_all", "lat", "lon"), np.full((1, 6, 1, 3), 0.8, np.float32))},
        coords={"exp": ["v10"], "time": t, "time_all": t, "lat": lat, "lon": lon},
    )
    mem = cv.attribution_memory(ds, hours=24.0)[0, :, 0]
    np.testing.assert_allclose(mem[:, 0], [0, 0.8, 0.8, 0.8, 0.8, 0])   # 6 to 24 h after leaving; 30 h -> 0
    assert not mem[:, 1].any()      # always in the current region: ITCHI already counts it
    assert not mem[:, 2].any()      # never inside
    assert not cv.attribution_memory(ds, hours=0.0).any()