"""
Verificación del NetCDF de periodos de retorno (v1.0) antes de curvas_lluvia.py.

Ejecutar desde scripts/ (Anaconda Prompt, entorno itchi):
    python verificar_periodos_retorno.py
"""

from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
NUEVO = REPO / "data/processed/mswep_v3_return_periods_may_nov.nc"
VIEJO = REPO / "data/processed/mswep_v3_return_periods_may_nov_v03.nc"

ds = xr.open_dataset(NUEVO)
seasons = [int(s) for s in str(ds.attrs.get("seasons_read", "")).split(",") if s]
print(f"1. Temporadas leídas: {len(seasons)} ({seasons[0]}-{seasons[-1]})" if seasons else "1. Sin atributo seasons_read")
print(f"   Duraciones: {list(ds['duration'].values)}; malla {ds.sizes['lat']} x {ds.sizes['lon']}")

# 2. Igual a la corrida anterior en lo que no cambió
if VIEJO.exists():
    with xr.open_dataset(VIEJO) as old:
        for v in ("gpd_u", "gpd_sigma", "gpd_rate", "gev_xi", "events_above_pct"):
            if v in old and v in ds:
                d = np.nanmax(np.abs(ds[v].values - old[v].values))
                print(f"2. {v}: diferencia máxima con la copia _v03 = {d:.3g}")
else:
    print("2. No está la copia _v03; se omite la comparación")

k = ds.sizes["rank"] - 1
for d in ds["duration"].values:
    sd = ds.sel(duration=d)
    u, rate = sd["gpd_u"].values, sd["gpd_rate"].values
    lr = sd["level_rate"].transpose("level", "lat", "lon").values
    lev = ds["level"].values

    # 3. level_rate: no creciente con el nivel y >= gpd_rate en el último nivel por debajo de u
    mono = np.nanmax(np.diff(lr, axis=0)) <= 1e-6
    j = np.clip(np.searchsorted(lev, np.nan_to_num(u, nan=np.inf), side="right") - 1, 0, lev.size - 1)
    below = np.take_along_axis(lr, j[None], 0)[0]
    ok = np.isfinite(u) & (sd["gpd_full_threshold"].values == 1) & (lev[j] <= u)
    frac = np.mean(below[ok] >= rate[ok] - 1e-6)
    print(f"3. {d} h: level_rate no creciente: {mono}; lambda bajo u >= lambda_u en {frac:.1%} de las celdas")

    # 4. season_peaks reproduce los picos guardados en la caja de México
    sp = sd["season_peaks"].sel(season=seasons).transpose("season", "prank", "lat_box", "lon_box").values
    pool = sp.reshape(-1, sp.shape[2], sp.shape[3])
    top = -np.sort(-np.where(np.isfinite(pool), pool, -np.inf), axis=0)[: k + 1]
    top = np.where(np.isfinite(top), top, np.nan)
    ref = sd["peaks"].sel(lat=ds["lat_box"].values, lon=ds["lon_box"].values).transpose("rank", "lat", "lon").values
    same = np.isclose(top, ref, rtol=1e-5, equal_nan=True).all(axis=0)
    sat = (sp[:, -1] >= ref[k]).any(axis=0)
    print(f"4. {d} h: picos por temporada reproducen 'peaks' en {same.mean():.1%} de la caja; "
          f"temporadas saturadas en {sat.mean():.1%}")

ds.close()
print("\nEsperado: 26 temporadas; diferencias 0; True y ~100 % en 3; ~100 % en 4 (menos las celdas saturadas).")
