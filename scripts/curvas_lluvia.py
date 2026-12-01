"""
ITCHI-CORE · Curvas de rareza de la lluvia para H_P de v1.0 (F1, paso 2)

Lee data/processed/mswep_v3_return_periods_may_nov.nc (scripts/periodos_retorno.py) y escribe
data/processed/mswep_v3_rainfall_curves_may_nov.nc con lo que necesita itchi.rainfall:

    gpd_u, gpd_rate        (duration, lat, lon)          umbral y eventos por temporada sobre él
    gpd_xi                 (duration, lat, lon)          forma por región de influencia (radio 300 km,
                                                         celdas de México en tierra); fuera de la caja de
                                                         México, la forma nacional
    gpd_xi_national        (duration)                    forma común de México (diagnóstico)
    gpd_sigma              (duration, lat, lon)          escala con la forma fija
    level_rate             (duration, level, lat, lon)   lambda empírica en niveles fijos, o bien
    node_level, node_rate  (duration, node, lat, lon)    nodos por píxel (percentiles P75-P99) si el
                                                         NetCDF de entrada no tiene level_rate
    cut_level[_lo,_hi]     (duration, cut, lat_box, lon_box)  lluvia de los nodos lambda = 3, ln 2,
                                                         0.105, 0.041 con intervalo bootstrap 5-95 % (si hay
                                                         season_peaks y --bootstrap > 0)

Además imprime los diagnósticos fijados en la especificación (sección 3.1, 4, 5 y 8) y, si hay
season_peaks y shapefile, la prueba de xi de Yucatán frente a Baja California.

Ejecutar desde scripts/ (Anaconda Prompt, entorno itchi):
    python curvas_lluvia.py
    python curvas_lluvia.py --bootstrap 1000 --prueba-xi
    python curvas_lluvia.py --radio-xi 0          (forma nacional única, como antes)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import itchi  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itchi.rainfall import LAMBDA_T2, LAMBDA_T10, LAMBDA_T25, empirical_rate
from itchi.return_periods import (
    bootstrap_common_xi,
    bootstrap_gpd_levels,
    fit_common_xi,
    fit_local_xi,
    gpd_rate,
    gpd_sigma_fixed_xi,
    threshold_excesses,
)

REPO = Path(__file__).resolve().parents[1]
GPD_CUTS = (3.0, LAMBDA_T2, LAMBDA_T10, LAMBDA_T25)  # nodos P95, T2, T10, T25 (eventos por temporada)
REGIONES = {"yucatan": ("04", "23", "31"), "baja_california": ("02", "03")}
CAJA_MEXICO = {"lat": (13.5, 33.5), "lon": (-119.0, -85.0)}


@dataclass
class ConfigCurvas:

    rp_file: str = str(REPO / "data/processed/mswep_v3_return_periods_may_nov.nc")
    percentiles_file: str = str(REPO / "data/processed/mswep_v3_{d}h_percentiles_may_nov.nc")
    percentiles_var: str = "p_wet_raw"
    shp: str = str(REPO / "data/external/mun23gw/mun23gw.shp")
    out_file: str = str(REPO / "data/processed/mswep_v3_rainfall_curves_may_nov.nc")
    xi_method: str = "lmom"
    min_excesos: int = 20
    bootstrap: int = 0
    prueba_xi: bool = False
    seed: int = 20261201
    radio_xi: float = 300.0              # km; 0 = forma nacional única (decisión del 1 dic 2026)
    radio_sensibilidad: float = 500.0    # km; solo diagnóstico (0 = omitir)
    min_pixeles_xi: int = 100


# ============================================================================
# NÚCLEO (NumPy; probado en tests/test_curvas_lluvia_script.py)
# ============================================================================


def curva_duracion(peaks: np.ndarray, gpd_u: np.ndarray, gpd_rate_: np.ndarray, full: np.ndarray,
                   mask: np.ndarray, xi_method: str = "lmom", min_excesses: int = 20,
                   lat: np.ndarray | None = None, lon: np.ndarray | None = None, radius_km: float = 0.0,
                   target_mask: np.ndarray | None = None, min_pixels: int = 100) -> dict:
    """
    Forma y escala por píxel para una duración.

    peaks: (K+1, ny, nx) picos mayores; mask: píxeles de México (tierra). La forma se estima solo con
    mask & full (umbral en la cola): nacional siempre y, con radius_km > 0, por región de influencia
    en target_mask (fuera, o con pocas celdas en el radio, la nacional). La escala, con la forma de
    cada píxel, en toda la malla.
    """
    _, exc, _ = threshold_excesses(peaks)
    sel = mask & (full == 1)
    fit = fit_common_xi(exc[:, sel], method=xi_method, min_excesses=min_excesses)
    xi = np.full(gpd_u.shape, fit["xi"])
    n_src = None
    if radius_km > 0 and lat is not None and lon is not None:
        loc = fit_local_xi(exc, lat, lon, radius_km, source_mask=sel, target_mask=target_mask,
                           min_excesses=min_excesses, min_pixels=min_pixels)
        xi = np.where(np.isfinite(loc["xi"]), loc["xi"], fit["xi"])
        n_src = loc["n_sources"]
    sigma = gpd_sigma_fixed_xi(exc, xi, method=xi_method, min_excesses=min_excesses)
    ok = np.isfinite(gpd_u) & np.isfinite(gpd_rate_)
    return {"xi": xi, "xi_national": fit["xi"], "sigma": np.where(ok, sigma, np.nan),
            "n_pixels": fit["n_pixels"], "at_bound": fit["at_bound"], "n_sources": n_src}


def ajuste_en_u(levels: np.ndarray, level_rate: np.ndarray, u, sigma, xi, rate) -> np.ndarray:
    """
    |log lambda_emp - log lambda_GPD| en el primer nivel fijo >= u, por píxel: cuánto se aparta
    la GPD de los conteos justo arriba del umbral (en u la curva es continua por construcción).
    """
    j = np.clip(np.searchsorted(levels, np.nan_to_num(u, nan=np.inf)), 0, levels.size - 1)
    x = levels[j]
    lam_e = np.take_along_axis(level_rate, j[None], axis=0)[0]
    lam_g = gpd_rate(x, u, sigma, xi, rate)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(np.log(lam_e / lam_g))


def nivel_empirico(lam: float, levels, level_rate, u, rate) -> np.ndarray:
    """Lluvia con lambda dada en la curva empírica (bisección en log x; lambda > rate)."""
    lo = np.full(np.shape(u), 1.0)
    hi = np.where(np.isfinite(u), u, np.nan)
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lm = empirical_rate(mid, levels, level_rate, u, rate)
        lo = np.where(lm > lam, mid, lo)
        hi = np.where(lm > lam, hi, mid)
    return np.where(np.isfinite(u) & (lam > rate), np.sqrt(lo * hi), np.nan)


def resumen(nombre: str, x: np.ndarray, mask: np.ndarray) -> str:
    v = x[mask & np.isfinite(x)]
    if v.size == 0:
        return f"{nombre}: sin datos"
    q = np.quantile(v, [0.1, 0.5, 0.9])
    return f"{nombre}: mediana {q[1]:.3g} (P10 {q[0]:.3g}, P90 {q[2]:.3g}, n = {v.size})"


# ============================================================================
# E/S
# ============================================================================


def mascara_y_estados(lat: np.ndarray, lon: np.ndarray, shp: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Píxeles con centro en México y clave de estado (CVEGEO[:2]) por píxel; None si no hay shp."""
    path = Path(shp)
    if not path.exists():
        print(f"Aviso: no existe {path}; se usa la caja de México (incluye mar) y no hay prueba de xi")
        return None, None
    import geopandas as gpd
    import shapely

    g = gpd.read_file(path).to_crs(4326)
    g["ent"] = g["CVEGEO"].astype(str).str.zfill(5).str[:2]
    est = g.dissolve("ent")
    lon2, lat2 = np.meshgrid(lon, lat)
    ent = np.full(lon2.shape, "", dtype="<U2")
    for clave, geom in est.geometry.items():
        ent[shapely.contains_xy(geom, lon2, lat2)] = clave
    return ent != "", ent


def nodos_percentil(cfg: ConfigCurvas, ds, d: int):
    """Nodos por píxel (Pq, eventos sobre Pq) cuando no hay level_rate."""
    import xarray as xr

    path = Path(cfg.percentiles_file.format(d=d))
    if "events_above_pct" not in ds or not path.exists():
        return None
    q = ds["quantile"].values
    with xr.open_dataset(path) as pds:
        lv = pds[cfg.percentiles_var].sel(quantile=list(q), method="nearest", tolerance=1e-6).load()
    lv = lv.reindex(lat=ds["lat"], lon=ds["lon"], method="nearest", tolerance=1e-3)
    return (lv.transpose("quantile", "lat", "lon").values,
            ds["events_above_pct"].sel(duration=d).transpose("quantile", "lat", "lon").values)


def run(cfg: ConfigCurvas | None = None):
    import xarray as xr

    cfg = ConfigCurvas() if cfg is None else cfg
    t0 = time.time()
    ds = xr.open_dataset(cfg.rp_file)
    if "peaks" not in ds:
        raise KeyError("El NetCDF no tiene 'peaks': correr periodos_retorno.py sin --sin-picos.")
    lat, lon = ds["lat"].values, ds["lon"].values
    durs = [int(d) for d in ds["duration"].values]
    mask, ent = mascara_y_estados(lat, lon, cfg.shp)
    caja = np.zeros((lat.size, lon.size), bool)
    caja[np.ix_((lat >= CAJA_MEXICO["lat"][0]) & (lat <= CAJA_MEXICO["lat"][1]),
                (lon >= CAJA_MEXICO["lon"][0]) & (lon <= CAJA_MEXICO["lon"][1]))] = True
    if mask is None:
        mask = caja.copy()
    seasons = np.array([int(s) for s in str(ds.attrs.get("seasons_read", "")).split(",") if s])

    out = xr.Dataset(coords={"duration": durs, "lat": lat, "lon": lon})
    sig, xis, xin, diag = [], [], [], {}
    has_levels = "level_rate" in ds
    nodes = {}
    for d in durs:
        sd = ds.sel(duration=d)
        peaks = sd["peaks"].transpose("rank", "lat", "lon").values.astype(float)
        u, rate = sd["gpd_u"].values, sd["gpd_rate"].values
        full = sd["gpd_full_threshold"].values
        c = curva_duracion(peaks, u, rate, full, mask, cfg.xi_method, cfg.min_excesos,
                           lat, lon, cfg.radio_xi, caja, cfg.min_pixeles_xi)
        sig.append(c["sigma"])
        xis.append(c["xi"])
        xin.append(c["xi_national"])
        print(f"\n{d} h: xi nacional = {c['xi_national']:.3f} ({cfg.xi_method}, {c['n_pixels']} píxeles"
              f"{', EN EL LÍMITE' if c['at_bound'] else ''})")
        if cfg.radio_xi > 0:
            print("  " + resumen(f"xi local ({cfg.radio_xi:.0f} km)", c["xi"], mask))
            if ent is not None:
                for r, claves in REGIONES.items():
                    print("    " + resumen(r, c["xi"], mask & np.isin(ent, claves)))
            if cfg.radio_sensibilidad > 0:
                c2 = curva_duracion(peaks, u, rate, full, mask, cfg.xi_method, cfg.min_excesos,
                                    lat, lon, cfg.radio_sensibilidad, caja, cfg.min_pixeles_xi)
                dif = np.abs(c2["xi"] - c["xi"])
                print("  " + resumen(f"|xi {cfg.radio_sensibilidad:.0f} km - xi {cfg.radio_xi:.0f} km|",
                                     dif, mask))
                if ent is not None:
                    for r, claves in REGIONES.items():
                        print("    " + resumen(f"{r} ({cfg.radio_sensibilidad:.0f} km)", c2["xi"],
                                               mask & np.isin(ent, claves)))
        print("  " + resumen("sigma (mm)", c["sigma"], mask))
        print(f"  píxeles de México sin curva GPD: {np.mean(~np.isfinite(c['sigma'][mask])):.1%}; "
              f"umbral en el piso de 1 mm: {np.mean(full[mask] == 0):.1%}")
        if has_levels:
            levels = ds["level"].values
            lr = sd["level_rate"].transpose("level", "lat", "lon").values
            dev = ajuste_en_u(levels, lr, u, c["sigma"], c["xi"], rate)
            m = mask & (full == 1)
            print(f"  ajuste GPD justo arriba de u: |dlog lambda| mediana {np.nanmedian(dev[m]):.3f}, "
                  f"P95 {np.nanquantile(dev[m], 0.95):.3f}")
            x10 = nivel_empirico(10.0, levels, lr, u, rate)
            print("  " + resumen("lluvia del corte 0->1 (lambda = 10, mm)", x10, mask))
            print("  " + resumen("lluvia del corte 1->2 (lambda = 3 = u, mm)", u, mask))
        else:
            nd = nodos_percentil(cfg, ds, d)
            if nd is not None:
                nodes[d] = nd
        if "events_above_pct" in sd:
            for qq in (0.75, 0.95):
                e = sd["events_above_pct"].sel(quantile=qq, method="nearest").values
                print("  " + resumen(f"lambda en P{int(qq * 100)} (eventos por temporada)", e, mask))
        diag[d] = {"xi_national": c["xi_national"], "n_pixels": c["n_pixels"]}

    out["gpd_u"] = ds["gpd_u"].transpose("duration", "lat", "lon")
    out["gpd_rate"] = ds["gpd_rate"].transpose("duration", "lat", "lon")
    out["gpd_sigma"] = (("duration", "lat", "lon"), np.stack(sig).astype(np.float32))
    out["gpd_xi"] = (("duration", "lat", "lon"), np.stack(xis).astype(np.float32))
    out["gpd_xi_national"] = (("duration",), np.asarray(xin, np.float64))
    if has_levels:
        out = out.assign_coords(level=ds["level"].values)
        out["level_rate"] = ds["level_rate"].transpose("duration", "level", "lat", "lon")
    elif len(nodes) == len(durs):
        out["node_level"] = (("duration", "node", "lat", "lon"), np.stack([nodes[d][0] for d in durs]))
        out["node_rate"] = (("duration", "node", "lat", "lon"), np.stack([nodes[d][1] for d in durs]))
    else:
        print("\nAviso: sin level_rate ni nodos de percentil; por debajo de u lambda queda indefinida "
              "(clases 0 y 1 no se distinguen). Correr de nuevo periodos_retorno.py (v1.0).")

    if "season_peaks" in ds and seasons.size:
        sp_all = ds["season_peaks"].sel(season=seasons)
        lat_b, lon_b = sp_all["lat_box"].values, sp_all["lon_box"].values
        mb = mask.astype(float)
        mb = xr.DataArray(mb, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))
        mb = mb.sel(lat=lat_b, lon=lon_b).values.astype(bool)
        k = int(ds["peaks"].sizes["rank"]) - 1
        if cfg.bootstrap > 0:
            out = out.assign_coords(cut=("cut", list(GPD_CUTS)), lat_box=lat_b, lon_box=lon_b)
            for name in ("cut_level", "cut_level_lo", "cut_level_hi"):
                out[name] = (("duration", "cut", "lat_box", "lon_box"),
                             np.full((len(durs), len(GPD_CUTS), lat_b.size, lon_b.size), np.nan, np.float32))
            for n, (d, xi) in enumerate(zip(durs, xis, strict=True)):
                sp = sp_all.sel(duration=d).transpose("season", "prank", "lat_box", "lon_box").values
                cells = np.nonzero(mb)
                xi_b = xr.DataArray(xi, coords={"lat": lat, "lon": lon}, dims=("lat", "lon")).sel(
                    lat=lat_b, lon=lon_b).values[cells]
                b = bootstrap_gpd_levels(sp[:, :, cells[0], cells[1]], k, GPD_CUTS, xi_b,
                                         n_boot=cfg.bootstrap, seed=cfg.seed, sigma_method=cfg.xi_method)
                for name, key in (("cut_level", "central"), ("cut_level_lo", "lo"), ("cut_level_hi", "hi")):
                    out[name].values[n][:, cells[0], cells[1]] = b[key]
                cruza = b["lo"][2] <= b["central"][1]
                print(f"  {d} h: intervalo del nodo T10 que alcanza el nodo T2: {np.nanmean(cruza):.1%}; "
                      f"temporadas saturadas (m insuficiente): {b['saturated'].mean():.1%}")
        if cfg.prueba_xi and ent is not None:
            eb = xr.DataArray(ent, coords={"lat": lat, "lon": lon}, dims=("lat", "lon")).sel(
                lat=lat_b, lon=lon_b).values
            res_xi = {}
            for d in durs:
                sp = sp_all.sel(duration=d).transpose("season", "prank", "lat_box", "lon_box").values
                fb = ds["gpd_full_threshold"].sel(duration=d, lat=lat_b, lon=lon_b).values == 1
                reg = {r: sp[:, :, np.isin(eb, c) & fb] for r, c in REGIONES.items()}
                r = bootstrap_common_xi(reg, k, n_boot=max(cfg.bootstrap, 1000), seed=cfg.seed,
                                        method=cfg.xi_method)
                a, bb = r["yucatan"], r["baja_california"]
                traslapan = a["lo"] <= bb["hi"] and bb["lo"] <= a["hi"]
                print(f"  prueba xi {d} h: Yucatán {a['xi']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}], "
                      f"Baja California {bb['xi']:.3f} [{bb['lo']:.3f}, {bb['hi']:.3f}] -> "
                      f"{'se traslapan: xi común' if traslapan else 'NO se traslapan: xi regional'}")
                res_xi[d] = {k_: {"xi": v["xi"], "lo": v["lo"], "hi": v["hi"],
                                  "n_pixels": int(reg[k_].shape[-1])} for k_, v in r.items()}
                res_xi[d]["traslapan"] = bool(traslapan)
            Path(cfg.out_file).with_suffix(".prueba_xi.json").write_text(json.dumps(res_xi, indent=2))

    out.attrs.update(
        framework="ITCHI-CORE", title="Rainfall rarity curves for ITCHI v1.0 (H_P)",
        source=cfg.rp_file, xi_method=cfg.xi_method, xi_radius_km=cfg.radio_xi,
        lambda_estimator="empirical (log-linear between nodes) below gpd_u; GPD with common xi above",
        code="scripts/curvas_lluvia.py, itchi.rainfall, itchi.return_periods",
    )
    enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
    out.to_netcdf(cfg.out_file, encoding=enc)
    ds.close()
    print(f"\nPROCESO TERMINADO · {(time.time() - t0) / 60:.1f} min · {cfg.out_file}")
    return out, diag


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Curvas de rareza de la lluvia para H_P (ITCHI v1.0)")
    ap.add_argument("--rp", default=ConfigCurvas.rp_file)
    ap.add_argument("--out", default=ConfigCurvas.out_file)
    ap.add_argument("--xi", choices=("lmom", "ml"), default=ConfigCurvas.xi_method)
    ap.add_argument("--bootstrap", type=int, default=0, help="réplicas del bootstrap de cortes (0 = no)")
    ap.add_argument("--prueba-xi", action="store_true", help="xi de Yucatán frente a Baja California")
    ap.add_argument("--radio-xi", type=float, default=ConfigCurvas.radio_xi,
                    help="radio de la región de influencia de xi, km (0 = xi nacional único)")
    ap.add_argument("--radio-sensibilidad", type=float, default=ConfigCurvas.radio_sensibilidad,
                    help="segundo radio, solo diagnóstico (0 = omitir)")
    a = ap.parse_args()
    run(ConfigCurvas(rp_file=a.rp, out_file=a.out, xi_method=a.xi, bootstrap=a.bootstrap,
                     prueba_xi=a.prueba_xi, radio_xi=a.radio_xi, radio_sensibilidad=a.radio_sensibilidad))
