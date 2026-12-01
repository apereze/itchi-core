"""
ITCHI-CORE · Figuras de los casos: ITCHI v1.0 (F1) frente a v0.3

Lee el caché de los casos con los dos experimentos (scripts/casos_v10.py) y guarda en
outputs/figures/casos/v10/:

    mapa_<caso>.png|pdf      máximo municipal del evento: v0.3, v1.0 y diferencia (v1.0 - v0.3),
                             con la trayectoria y los municipios con declaratoria
    mosaico_diferencia.png   diferencia municipal de los 7 casos
    mosaico_v10.png          ITCHI municipal v1.0 de los 7 casos
    deslizamientos.png       H_P (6 h) e ITCHI del municipio de cada deslizamiento, v0.3 y v1.0,
                             con la extensión de 72 h después de la última posición (v1.0)

ITCHI se dibuja como valor continuo en [0, 1] (sin clases SIAT).

Ejecutar desde scripts/ (Anaconda Prompt, entorno itchi), después de casos_v10.py:
    python figuras_casos_v10.py
    python figuras_casos_v10.py --casos ODILE2014 EARL2016
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import itchi  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cartopy.crs as ccrs
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from itchi import cases as cv
from itchi.municipal import find_municipio, municipal_values, paint_municipal
from itchi.plotting import MapStyle, configure_map_axis, get_crameri_colormap

EXPERIMENTOS = {"v03": None, "v10": "configs/experiments/v10_rp.yaml"}
NOMBRES = {"v03": "ITCHI v0.3 (percentiles)", "v10": "ITCHI v1.0 (periodos de retorno)"}
PC = ccrs.PlateCarree()
FORMATOS = ("png", "pdf")


def cmap(nombre: str, respaldo: str, reverse: bool = False):
    try:
        return get_crameri_colormap(nombre, reverse=reverse)
    except (ImportError, AttributeError):
        return plt.get_cmap(respaldo + ("_r" if reverse else ""))


CMAP_ITCHI = cmap("lajolla", "YlOrRd", reverse=True)
CMAP_DIF = cmap("vik", "RdBu_r")
NORM_ITCHI = mcolors.Normalize(0.0, 1.0)
NORM_DIF = mcolors.TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)


def titulo(case: str) -> str:
    return f"{cv.CASES[case]['name'].title()} ({cv.CASES[case]['season']})"


def guardar(fig, out_dir: Path, nombre: str) -> None:
    ok = True
    for ext in FORMATOS:
        f = out_dir / f"{nombre}.{ext}"
        try:
            fig.savefig(f, bbox_inches="tight", dpi=200)
        except OSError as exc:            # p. ej. el archivo está abierto en otro programa (Windows)
            ok = False
            print(f"NO se pudo guardar {f}: {exc}. ¿Está abierto en otro programa? Ciérralo y vuelve a correr.")
    plt.close(fig)
    if ok:
        print("guardada", out_dir / nombre)


def recuadro(lon, lat, mask, margen: float = 1.0):
    """Extensión (lon, lat) de las celdas de mask con margen, recortada a la malla."""
    if not mask.any():
        return (lon.min(), lon.max()), (lat.min(), lat.max())
    jj, ii = np.nonzero(mask)
    lo = (max(lon[ii].min() - margen, lon.min()), min(lon[ii].max() + margen, lon.max()))
    la = (max(lat[jj].min() - margen, lat.min()), min(lat[jj].max() + margen, lat.max()))
    return lo, la


def estilo(lo, la, label_size: float = 8.0) -> MapStyle:
    """MapStyle con marcas que dividen exactamente el recuadro."""
    paso = 2.0 if max(lo[1] - lo[0], la[1] - la[0]) <= 10 else 4.0 if max(lo[1] - lo[0], la[1] - la[0]) <= 24 else 8.0
    lo = (np.floor(lo[0] / paso) * paso, np.ceil(lo[1] / paso) * paso)
    la = (np.floor(la[0] / paso) * paso, np.ceil(la[1] / paso) * paso)
    return MapStyle(lon_extent=lo, lat_extent=la, lon_tick_spacing=paso, lat_tick_spacing=paso,
                    grid_spacing=paso / 2, label_size=label_size, coastline_linewidth=0.6,
                    border_linewidth=0.5, spine_linewidth=1.0)


def trayectoria(ax, C: dict) -> None:
    tr, ds = C["track"], C["ds"]
    ax.plot(tr["lon"], tr["lat"], "-", color="0.25", lw=0.8, transform=PC, zorder=6)
    ax.plot(ds["track_lon"].values, ds["track_lat"].values, "o", ms=2.0, color="k", transform=PC, zorder=7)


def declaratorias(C: dict, decl) -> set:
    if decl is None:
        return set()
    return set(cv.declaratoria_inicio(decl, cv.CASES[C["case"]]["atcf"]).index)


def campos_municipales(C: dict) -> dict[str, np.ndarray]:
    """Máximo del evento por municipio pintado en la malla, por experimento, y la diferencia."""
    ds = C["ds"]
    shape = (ds.sizes["lat"], ds.sizes["lon"])
    mun = cv.municipal_event(C).max("time")
    g = {e: paint_municipal(mun.sel(exp=e).values, C["pix"], C["codes"], shape) for e in EXPERIMENTOS}
    g["dif"] = g["v10"] - g["v03"]
    return g


def panel(ax, C, campo, norm, cmap_, st, decl_codes, titulo_panel):
    ds = C["ds"]
    configure_map_axis(ax, crs=PC, style=st)
    f = np.where(np.isfinite(campo) & (C["land"]), campo, np.nan)
    art = ax.pcolormesh(ds["lon"].values, ds["lat"].values, f, cmap=cmap_, norm=norm, transform=PC,
                        shading="nearest", rasterized=True, zorder=2)
    if decl_codes:
        gdf = C["gdf"]
        sel = gdf[gdf["CVEGEO"].astype(str).str.zfill(5).isin(decl_codes)]
        if len(sel):
            ax.add_geometries(sel.geometry, crs=PC, facecolor="none", edgecolor="k", linewidth=0.5, zorder=5)
    trayectoria(ax, C)
    ax.set_title(titulo_panel, fontsize=9)
    return art


def mapa_caso(C: dict, decl, out_dir: Path) -> None:
    ds, g = C["ds"], campos_municipales(C)
    lon, lat = ds["lon"].values, ds["lat"].values
    lo, la = recuadro(lon, lat, ((g["v03"] > 0) | (g["v10"] > 0)) & C["land"])
    st = estilo(lo, la)
    dc = declaratorias(C, decl)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), subplot_kw={"projection": PC}, layout="constrained")
    a = panel(axes[0], C, g["v03"], NORM_ITCHI, CMAP_ITCHI, st, dc, NOMBRES["v03"])
    panel(axes[1], C, g["v10"], NORM_ITCHI, CMAP_ITCHI, st, dc, NOMBRES["v10"])
    b = panel(axes[2], C, g["dif"], NORM_DIF, CMAP_DIF, st, dc, "Diferencia (v1.0 − v0.3)")
    fig.colorbar(a, ax=axes[:2], shrink=0.8, label="ITCHI municipal (máximo del evento)")
    fig.colorbar(b, ax=axes[2], shrink=0.8, label="Δ ITCHI")
    fig.suptitle(f"{titulo(C['case'])} · {len(dc)} municipios con declaratoria (contorno negro)")
    guardar(fig, out_dir, f"mapa_{C['case'].lower()}")


def mosaico(Cs: dict, decl, out_dir: Path, campo: str) -> None:
    n = len(Cs)
    filas = int(np.ceil(n / 2))
    fig, axes = plt.subplots(filas, 2, figsize=(10, 3.2 * filas), subplot_kw={"projection": PC},
                             layout="constrained", squeeze=False)
    norm, cm = (NORM_DIF, CMAP_DIF) if campo == "dif" else (NORM_ITCHI, CMAP_ITCHI)
    art = None
    for ax, (case, C) in zip(axes.flat, Cs.items(), strict=False):
        g = campos_municipales(C)
        ds = C["ds"]
        lo, la = recuadro(ds["lon"].values, ds["lat"].values, ((g["v03"] > 0) | (g["v10"] > 0)) & C["land"])
        art = panel(ax, C, g[campo], norm, cm, estilo(lo, la, 7.0), declaratorias(C, decl), titulo(case))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    etiqueta = "Δ ITCHI (v1.0 − v0.3)" if campo == "dif" else "ITCHI v1.0 municipal"
    fig.colorbar(art, ax=axes, shrink=0.5, aspect=30, label=etiqueta)
    fig.legend(handles=[Line2D([], [], color="k", lw=0.8, label="Municipio con declaratoria")],
               loc="lower center", frameon=False)
    guardar(fig, out_dir, "mosaico_diferencia" if campo == "dif" else "mosaico_v10")


def serie_deslizamiento(ax1, ax2, C: dict, antes_h: float = 120.0, despues_h: float = 24.0) -> str:
    case, ds = C["case"], C["ds"]
    d = cv.DESLIZAMIENTOS[case]
    cve = find_municipio(C["gdf"], d["municipio"], d["cve_ent"], d.get("cvegeo"))
    te = cv.t_event_utc(case)
    dh = pd.Timedelta(hours=d["incertidumbre_h"])
    t_all = pd.DatetimeIndex(ds["time_all"].values)
    estilos = {"v03": dict(ls="--", color="0.45"), "v10": dict(ls="-", color="C3")}
    for e, kw in estilos.items():
        hp = municipal_values(ds["H_P_cont"].sel(exp=e).values, C["pix"], [cve])[0]
        ax2.step(t_all, hp, where="pre", lw=1.4, label=f"$H_P$ {e}", **kw)
        it = cv.municipal_event(C).sel(exp=e, mun=cve)
        ax1.plot(pd.DatetimeIndex(it["time"].values), it.values, marker="o", ms=3, lw=1.6, label=f"ITCHI {e}", **kw)
    if ds.attrs.get("ext_applies", 0):
        t_last = pd.DatetimeIndex(ds["time"].values).max()
        for campo, kw, nombre in (("ITCHI_ext", dict(color="C3", lw=2.2, alpha=0.6), "con peso"),
                                  ("ITCHI_ext_flat", dict(color="C3", lw=1.0, ls=":"), "sin peso")):
            se = cv.municipal_series(C, campo, "v10", cve)
            se = se[se.index > t_last]
            ax1.step(se.index, se.values, where="pre", label=f"ITCHI v10 extendido ({nombre})", **kw)
        ax1.axvline(t_last, color="C3", lw=0.8, ls="--")
    for ax in (ax1, ax2):
        ax.axvspan(te - dh, te + dh, color="0.85", zorder=0)
        ax.axvline(te, color="k", lw=1.0)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(te - pd.Timedelta(hours=antes_h), te + pd.Timedelta(hours=despues_h))
        ax.grid(alpha=0.3)
    ax1.set_ylabel("ITCHI municipal")
    ax2.set_ylabel("$H_P$ municipal (6 h)")
    ax1.set_title(f"{titulo(case)} · {d['municipio']} ({cve}) · {d['evento']}", fontsize=9)
    ax1.legend(fontsize=8, loc="upper left")
    ax2.legend(fontsize=8, loc="upper left")
    return cve


def deslizamientos(Cs: dict, out_dir: Path) -> None:
    casos = [c for c in cv.DESLIZAMIENTOS if c in Cs]
    if not casos:
        return
    fig, axes = plt.subplots(2, len(casos), figsize=(6.5 * len(casos), 6), sharey="row", layout="constrained",
                             squeeze=False)
    for k, case in enumerate(casos):
        serie_deslizamiento(axes[0, k], axes[1, k], Cs[case])
        axes[1, k].tick_params(axis="x", labelrotation=30)
    fig.suptitle("Municipio del deslizamiento: banda gris = hora del evento ± incertidumbre")
    guardar(fig, out_dir, "deslizamientos")


def run(casos) -> None:
    cfg = cv.CaseConfig(experiments=dict(EXPERIMENTOS))
    out_dir = Path(cfg.fig_dir) / "v10"
    out_dir.mkdir(parents=True, exist_ok=True)
    decl = cv.load_declaratorias(cfg)
    if decl is None:
        print("Aviso: sin archivo de declaratorias; los mapas van sin contornos")
    Cs = {case: cv.load_or_compute(case, cfg) for case in casos}
    for C in Cs.values():
        mapa_caso(C, decl, out_dir)
    if set(casos) == set(cv.CASES):       # los mosaicos solo con todos los casos (no se sobrescriben con menos)
        mosaico(Cs, decl, out_dir, "dif")
        mosaico(Cs, decl, out_dir, "v10")
    else:
        print("mosaicos omitidos: se hacen solo con todos los casos")
    deslizamientos(Cs, out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Figuras de los casos, ITCHI v1.0 frente a v0.3")
    ap.add_argument("--casos", nargs="+", default=list(cv.CASES), choices=list(cv.CASES))
    a = ap.parse_args()
    run(a.casos)
