#!/usr/bin/env python3
"""Paso 21: sensibilidad de la curacion a los umbrales (Tabla S11).

Repite la etapa de decision del curador (filtros + agrupacion de casi duplicados, 02_filtrar_dividir.curar)
sobre las medidas guardadas en resultados/manifiesto.csv, variando un umbral cada vez y dejando los demas como en
el estudio. No vuelve a medir las imagenes ni reentrena: describe cuantas fotografias se conservan y de que especies.

Salidas en <resultados>/revision/:
  sensibilidad_umbrales.csv               una fila por ajuste: aceptacion global, especie con menor aceptacion,
                                          mayor cambio por especie respecto al estudio
  sensibilidad_umbrales_por_especie.csv   aceptacion (%) de cada especie en cada ajuste
Uso:  python 21_sensibilidad_umbrales.py [--config config_articulo.json]
"""
import argparse, copy, importlib.util, os, sys
from pathlib import Path
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from comun import cargar_config

spec = importlib.util.spec_from_file_location("filtrar", AQUI / "02_filtrar_dividir.py")
filtrar = importlib.util.module_from_spec(spec); spec.loader.exec_module(filtrar)

# (umbral, valores alternativos); el valor del estudio se toma de la configuracion
AJUSTES = [("conf_min", [0.20, 0.30]), ("area_min", [0.010, 0.030]), ("nitidez_min", [40.0, 80.0]),
           ("brillo_min", [60.0, 80.0]), ("brillo_min_rescate", [35.0, 55.0]), ("conf_rescate", [0.60, 0.80]),
           ("hamming_global", [8, 12]), ("hamming_recorte", [4, 8])]


CACHE = None  # carpeta de resultados parciales: permite interrumpir y continuar


def aceptacion(df, cfg, nombre):
    f = CACHE / f"{nombre}.csv"
    if f.exists():
        esp = pd.read_csv(f, index_col=0).iloc[:, 0]
    else:
        d = filtrar.curar(df.copy(), cfg)
        esp = d.groupby("clase")["curada"].mean() * 100
        esp.to_frame("aceptacion").to_csv(f)
        n = d.groupby("clase").size()
        esp.attrs["n"] = n
    n = pd.read_csv(Path(cfg["resultados"]) / "resumen_filtros.csv", index_col="clase")["legibles"]
    glob = (esp * n.reindex(esp.index)).sum() / n.reindex(esp.index).sum()
    return esp, glob


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    cfg = cargar_config(ap.parse_args().config)
    res = Path(cfg["resultados"])
    global CACHE
    CACHE = res / "revision" / "sensibilidad_parcial"; CACHE.mkdir(parents=True, exist_ok=True)
    df, _, _ = filtrar.cargar_manifiesto(res)
    base_esp, base_glob = aceptacion(df, cfg, "estudio")
    filas, por_esp = [], {"estudio": base_esp}
    filas.append(dict(umbral="estudio", valor="", aceptacion_global=base_glob, especie_min=base_esp.idxmin(),
                      aceptacion_min=base_esp.min(), max_cambio_especie=0.0, especie_max_cambio="",
                      especies_cambio_mayor_5=0))
    for clave, valores in AJUSTES:
        for v in valores:
            c = copy.deepcopy(cfg); c["filtros"][clave] = v
            nombre = f"{clave}={v}"
            esp, glob = aceptacion(df, c, nombre)
            dif = (esp - base_esp); por_esp[nombre] = esp
            filas.append(dict(umbral=clave, valor=v, valor_estudio=cfg["filtros"][clave], aceptacion_global=glob,
                              especie_min=esp.idxmin(), aceptacion_min=esp.min(),
                              max_cambio_especie=dif.abs().max(), especie_max_cambio=dif.abs().idxmax(),
                              especies_cambio_mayor_5=int((dif.abs() > 5).sum())))
            print(f"{nombre:28s} global {glob:5.1f}  min {esp.min():5.1f} ({esp.idxmin()})  max cambio {dif.abs().max():4.1f}", flush=True)
    out = res / "revision"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).round(2).to_csv(out / "sensibilidad_umbrales.csv", index=False, encoding="utf-8")
    pd.DataFrame(por_esp).round(2).to_csv(out / "sensibilidad_umbrales_por_especie.csv", encoding="utf-8")
    print("->", out / "sensibilidad_umbrales.csv")


if __name__ == "__main__":
    main()
