#!/usr/bin/env python
"""Extrae del arbol de originales (raw_root) las fotografias de las 19 clases con las que se entrenaron los modelos.

Lee resultados/splits.csv (la lista exacta de fotografias, su clase y su particion) y copia cada original a:
    <destino>/<clase>/<archivo>                       (por defecto)
    <destino>/<particion>/<clase>/<archivo>           (con --por-particion)

Opciones:
    --destino RUTA        carpeta de salida (por defecto: <raw_root>/../clases_entrenamiento)
    --por-particion       separa en train / val / test
    --solo-curadas        solo las fotos aceptadas por el pipeline (curada == True)
    --clases "A,B"        limita a algunas clases (nombre exacto, separado por comas)
    --fuente-cruzada      limita a las 6 especies de la prueba entre fuentes (las que tienen fotos de Macaulay y de iNaturalist)
    --enlace              crea enlaces duros en vez de copiar (mismo disco; no ocupa espacio extra)
    --config ARCHIVO      config.json alternativo
Escribe <destino>/lista_extraida.csv y resultados/extraer_clases.log. No modifica los originales."""
import argparse
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from comun import cargar_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--destino", default=None)
    ap.add_argument("--por-particion", action="store_true")
    ap.add_argument("--solo-curadas", action="store_true")
    ap.add_argument("--clases", default=None)
    ap.add_argument("--fuente-cruzada", action="store_true")
    ap.add_argument("--enlace", action="store_true")
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    raw = Path(cfg["raw_root"])
    res = Path(cfg["resultados"])
    df = pd.read_csv(res / "splits.csv", low_memory=False)
    destino = Path(args.destino) if args.destino else raw.parent / "clases_entrenamiento"
    destino.mkdir(parents=True, exist_ok=True)

    df["fuente"] = df.archivo.str.startswith("inat_").map({True: "iNaturalist", False: "Macaulay"})
    if args.solo_curadas:
        df = df[df.curada == True]
    if args.clases:
        pedidas = [c.strip() for c in args.clases.split(",")]
        df = df[df.clase.isin(pedidas)]
    if args.fuente_cruzada:
        n = df.groupby("clase").fuente.nunique()
        con_ambas = n[n == 2].index
        df = df[df.clase.isin(con_ambas)]

    log = open(res / "extraer_clases.log", "a", encoding="utf-8")
    def p(t=""):
        print(t); log.write(t + "\n"); log.flush()

    p(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} | {' '.join(sys.argv[1:])} =====")
    p(f"Originales: {raw}\nDestino:    {destino}\nFotografias a extraer: {len(df)} de {df.clase.nunique()} clases")

    filas, copiadas, existentes, faltan = [], 0, 0, 0
    for i, r in enumerate(df.itertuples(index=False), 1):
        origen = raw / r.carpeta_raw / r.archivo
        sub = (Path(r.particion) if args.por_particion else Path("")) / r.clase
        salida = destino / sub / r.archivo
        if not origen.exists():
            faltan += 1; estado = "falta_en_originales"
        elif salida.exists() and salida.stat().st_size == origen.stat().st_size:
            existentes += 1; estado = "ya_estaba"
        else:
            salida.parent.mkdir(parents=True, exist_ok=True)
            tmp = salida.with_name("." + salida.name + ".part")
            if args.enlace:
                try:
                    if salida.exists(): salida.unlink()
                    os.link(origen, salida)
                except OSError:
                    shutil.copy2(origen, tmp); tmp.replace(salida)
            else:
                shutil.copy2(origen, tmp); tmp.replace(salida)
            copiadas += 1; estado = "extraida"
        filas.append({"archivo": r.archivo, "clase": r.clase, "particion": r.particion, "fuente": r.fuente,
                      "curada": r.curada, "ruta_destino": str(sub / r.archivo), "estado": estado})
        if i % 2000 == 0:
            p(f"   {i}/{len(df)}")

    out = pd.DataFrame(filas)
    out.to_csv(destino / "lista_extraida.csv", index=False)
    p(f"\nExtraidas: {copiadas} | ya estaban: {existentes} | faltan en originales: {faltan}")
    p("\nFotografias por clase y fuente:")
    p(out.groupby(["clase", "fuente"]).size().unstack(fill_value=0).to_string())
    if faltan:
        p("\nAVISO: faltan originales; ejecute 00b_reconstruir_dataset.py para ver cuales.")
    log.close()


if __name__ == "__main__":
    main()
