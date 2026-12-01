"""
ITCHI-CORE · Casos con ITCHI v1.0 (F1) frente a v0.3

Calcula los 7 casos del catálogo (itchi.cases.CASES) con dos experimentos:

    v03  configs/default.yaml                  H_P por la matriz de percentiles (v0.3)
    v10  configs/experiments/v10_rp.yaml       H_P por periodos de retorno (v1.0, F1)

El viento, los radios y los pesos son los mismos; solo cambia H_P. Escribe en
outputs/diagnostics/casos/:

    comparacion_v03_v10.csv        resumen por caso y experimento
    municipios_v03_v10.csv         máximo del evento por municipio (ITCHI, H_P, H_W)

Requiere data/processed/mswep_v3_rainfall_curves_may_nov.nc (scripts/curvas_lluvia.py).
El caché de cada caso se recalcula si tenía otros experimentos.

Ejecutar desde scripts/ (Anaconda Prompt, entorno itchi):
    python casos_v10.py
    python casos_v10.py --casos ODILE2014 CRISTOBAL2020
    python casos_v10.py --force          (recalcula aunque exista el caché)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import itchi  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itchi import cases as cv

EXPERIMENTOS = {"v03": None, "v10": "configs/experiments/v10_rp.yaml"}
UMBRALES = (0.25, 0.5, 0.75, 1.0)      # H_P de un eje en P95, T2, T10, T25 (descriptivos)


def resumen_caso(C: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resumen por experimento y valores municipales del máximo del evento."""
    campos = {f: cv.municipal_event(C, f).max("time") for f in ("ITCHI", "H_P", "H_W")}
    mun = pd.concat(
        [pd.DataFrame({"case": C["case"], "exp": e, "cvegeo": C["codes"],
                       **{f: campos[f].sel(exp=e).values for f in campos}})
         for e in campos["ITCHI"]["exp"].values],
        ignore_index=True,
    )
    filas = []
    for e, g in mun.groupby("exp", sort=False):
        pos = g[g["ITCHI"] > 0]
        fila = {"case": C["case"], "exp": e, "municipios_con_itchi": len(pos),
                "itchi_max": g["ITCHI"].max(), "itchi_mediana": pos["ITCHI"].median(),
                "itchi_p90": pos["ITCHI"].quantile(0.9), "hp_max": g["H_P"].max(),
                "lluvia_domina": float(np.mean(pos["H_P"] > pos["H_W"])) if len(pos) else np.nan}
        for u in UMBRALES:
            fila[f"mun_itchi_ge_{u:g}"] = int((g["ITCHI"] >= u - 1e-9).sum())
        filas.append(fila)
    res = pd.DataFrame(filas)
    ds = C["ds"]
    res["extension"] = int(ds.attrs.get("ext_applies", 0))
    if res["extension"].iloc[0]:
        stat = ds.attrs.get("municipal_stat", "max")
        for e in res["exp"]:
            ext = cv.municipal_values(ds["ITCHI_ext"].sel(exp=e).values, C["pix"], C["codes"], stat).max(axis=1)
            base = campos["ITCHI"].sel(exp=e).values
            res.loc[res["exp"] == e, "mun_ext_nuevos_ge_0.5"] = int(((ext >= 0.5) & (base < 0.5)).sum())
    w = mun.pivot_table(index="cvegeo", columns="exp", values="ITCHI")
    if {"v03", "v10"} <= set(w.columns):
        d = w["v10"] - w["v03"]
        res.loc[res["exp"] == "v10", "mun_sube_0.1"] = int((d > 0.1).sum())
        res.loc[res["exp"] == "v10", "mun_baja_0.1"] = int((d < -0.1).sum())
    return res, mun


def run(casos, force: bool = False) -> pd.DataFrame:
    cfg = cv.CaseConfig(experiments=dict(EXPERIMENTOS))
    out_dir = cfg.cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    resumenes, municipios = [], []
    t0 = time.time()
    for case in casos:
        C = cv.load_or_compute(case, cfg, force=force)
        r, m = resumen_caso(C)
        resumenes.append(r)
        municipios.append(m)
        print(r.drop(columns="case").to_string(index=False, float_format=lambda x: f"{x:.2f}"), "\n")
    tabla = pd.concat(resumenes, ignore_index=True)
    tabla.to_csv(out_dir / "comparacion_v03_v10.csv", index=False)
    pd.concat(municipios, ignore_index=True).to_csv(out_dir / "municipios_v03_v10.csv", index=False)
    print(f"PROCESO TERMINADO · {(time.time() - t0) / 60:.1f} min · {out_dir / 'comparacion_v03_v10.csv'}")
    return tabla


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Casos con ITCHI v1.0 frente a v0.3")
    ap.add_argument("--casos", nargs="+", default=list(cv.CASES), choices=list(cv.CASES))
    ap.add_argument("--force", action="store_true", help="recalcula aunque exista el caché")
    a = ap.parse_args()
    run(a.casos, a.force)
