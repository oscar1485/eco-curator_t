#!/usr/bin/env python3
"""Paso 8: materializa el dataset de cada condicion experimental.

Durante el entrenamiento las condiciones no son carpetas distintas: todas salen de resultados/splits.csv,
que tiene una fila por foto con su particion y unas columnas (con_ave, curada, control_D) que dicen a que
condicion pertenece. Este script convierte eso en algo que se puede abrir y compartir:

  1. Listados (siempre):  resultados/listas/<condicion>_<particion>.csv  y  resumen_listas.csv
  2. Carpetas (opcional): <data_out>/datasets/<condicion>/<particion>/<especie>/<imagen>.jpg
     con la estructura estandar de "una carpeta por clase", lista para cualquier otro entrenamiento.

Uso:
  python 08_exportar_datasets.py                 solo listados (segundos, no necesita las imagenes)
  python 08_exportar_datasets.py --carpetas      listados + carpetas con enlaces simbolicos (no ocupa espacio)
  python 08_exportar_datasets.py --carpetas --copiar    copia real de los archivos (para comprimir o publicar)
"""
import argparse
import os
import shutil
from pathlib import Path

import pandas as pd

from comun import CONDICIONES, TESTS, cargar_config, ruta_vista, seleccionar, seleccionar_test

COLUMNAS = ["clase", "archivo", "imagen", "origen", "causa", "conf", "nitidez", "brillo_ave_p90", "grupo_dup"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpetas", action="store_true", help="crear tambien las carpetas por condicion")
    ap.add_argument("--copiar", action="store_true", help="copiar los archivos en vez de enlazarlos")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = cargar_config(args.config)
    res = Path(cfg["resultados"])
    listas = res / "listas"
    listas.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(res / "splits.csv")
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    resumen = []
    for cond, (filtro, vista) in CONDICIONES.items():
        partes = {"train": seleccionar(df, cond, "train"), "val": seleccionar(df, cond, "val")}
        for t in TESTS:
            partes[t] = seleccionar_test(df, t)
        for parte, d in partes.items():
            d = d.copy()
            # ruta relativa a data_out de la imagen que ve el modelo en esta condicion
            d["imagen"] = [os.path.relpath(ruta_vista(f, vista, cfg["data_out"]), cfg["data_out"]) for _, f in d.iterrows()]
            d[COLUMNAS].sort_values(["clase", "archivo"]).to_csv(listas / f"{cond}_{parte}.csv", index=False)
            resumen.append({"condicion": cond, "vista": vista, "particion": parte, "imagenes": len(d),
                            "clases": d["clase"].nunique(), "min_por_clase": int(d.groupby("clase").size().min()),
                            "max_por_clase": int(d.groupby("clase").size().max())})
            if args.carpetas:
                base = Path(cfg["data_out"]) / "datasets" / cond / parte
                if base.exists():
                    shutil.rmtree(base)
                for _, f in d.iterrows():
                    origen = Path(cfg["data_out"]) / f["imagen"]
                    destino = base / f["clase"] / origen.name
                    destino.parent.mkdir(parents=True, exist_ok=True)
                    if args.copiar:
                        shutil.copy2(origen, destino)
                    else:
                        os.symlink(origen, destino)
    r = pd.DataFrame(resumen)
    r.to_csv(listas / "resumen_listas.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.to_string(index=False))
    print(f"\nListados en {listas}")
    if args.carpetas:
        print(f"Carpetas en {Path(cfg['data_out']) / 'datasets'} ({'copias' if args.copiar else 'enlaces simbolicos'})")


if __name__ == "__main__":
    main()
