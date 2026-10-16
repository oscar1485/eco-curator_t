#!/usr/bin/env python3
"""Paso 0a: prepara las carpetas y muestra que hay que obtener.

Crea originales/<especie>/ (donde van las fotografias) y resultados/, y resume datos/imagenes.csv por especie y fuente.
No descarga nada. Es idempotente.
Uso:  python 00a_preparar_dataset.py
"""
import pandas as pd

from comun_dataset import cargar_config, leer_manifiesto, ruta


def main():
    cfg = cargar_config()
    M = leer_manifiesto(cfg)
    raw, res = ruta(cfg["raw_root"]), ruta(cfg["resultados"])
    for c in sorted(M.carpeta_raw.unique()):
        (raw / c).mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    t = M.pivot_table(index="especie", columns="fuente", values="archivo", aggfunc="size", fill_value=0)
    t["total"] = t.sum(axis=1)
    print(t.to_string())
    print(f"\nTotal: {len(M)} fotografias de {M.especie.nunique()} especies")
    print(f"  iNaturalist:      {int((M.fuente == 'iNaturalist').sum())}  -> python 00b_descargar_inaturalist.py")
    print(f"  Macaulay Library: {int((M.fuente == 'Macaulay Library').sum())}  -> python 00c_macaulay.py --preparar-solicitud")
    print(f"Carpetas creadas en {raw}")
    print("Despues: python 00d_verificar_dataset.py y, con todo verificado, python 01_extraer.py")


if __name__ == "__main__":
    main()
