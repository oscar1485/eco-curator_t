#!/usr/bin/env python3
"""Paso 0d: comprueba que la carpeta originales/ contiene exactamente las fotografias de la lista.

Para cada fotografia de datos/imagenes.csv mira si esta en originales/<carpeta>/<archivo> y, si la lista tiene su
huella perceptual, si coincide (Hamming <= 6). Las fotografias sin huella en la lista (reemplazos de Macaulay
Library) se dan por verificadas si existen y se pueden leer. Informa ademas de los archivos sobrantes (fotos que no
estan en la lista), que 01_extraer.py incluiria por error.

Uso:
  python 00d_verificar_dataset.py                 completo (calcula la huella de cada foto; unos minutos)
  python 00d_verificar_dataset.py --rapido        solo comprueba que los archivos existen
  python 00d_verificar_dataset.py --apartar-sobrantes   mueve los sobrantes a originales_fuera_del_manifiesto/
Escribe resultados/verificacion_dataset.csv (una fila por fotografia) y resultados/verificacion_dataset.log.
"""
import argparse
import hashlib
import shutil
import sys
from datetime import datetime

import pandas as pd

from comun_dataset import EXTS, UMBRAL_HASH, Registro, cargar_config, hamming, leer_manifiesto, phash_archivo, ruta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--apartar-sobrantes", action="store_true")
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    raw, res = ruta(cfg["raw_root"]), ruta(cfg["resultados"])
    res.mkdir(parents=True, exist_ok=True)
    sys.stdout = Registro(res / "verificacion_dataset.log")
    print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} | {' '.join(sys.argv[1:])} =====")
    M = leer_manifiesto(cfg)
    print(f"Lista: {len(M)} fotografias | carpeta: {raw}")

    filas = []
    for k, r in enumerate(M.itertuples(index=False), 1):
        p = raw / r.carpeta_raw / r.archivo
        f = {"especie": r.especie, "carpeta_raw": r.carpeta_raw, "archivo": r.archivo, "fuente": r.fuente,
             "tipo_id": r.tipo_id, "existe": p.exists(), "hamming": "", "coincide": "", "phash": "", "sha256": ""}
        if f["existe"] and not args.rapido:
            h = phash_archivo(p)
            if h and r.phash_global:
                f["hamming"] = hamming(h, r.phash_global)
                f["coincide"] = f["hamming"] <= UMBRAL_HASH
            else:
                f["coincide"] = bool(h)                     # sin huella de referencia: basta con que se pueda leer
            f["phash"] = h or ""
            f["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        filas.append(f)
        if k % 2000 == 0:
            print(f"   {k}/{len(M)}", flush=True)
    V = pd.DataFrame(filas)
    V.to_csv(res / "verificacion_dataset.csv", index=False, encoding="utf-8")

    ok = V.existe if args.rapido else (V.coincide == True)
    s = V.assign(ok=ok).groupby(["especie", "fuente"]).agg(esperadas=("archivo", "size"), presentes=("existe", "sum"),
                                                          verificadas=("ok", "sum")).reset_index()
    pd.set_option("display.width", 200)
    print("\n" + s.to_string(index=False))
    t = V.assign(ok=ok).groupby(["fuente", "tipo_id"]).agg(esperadas=("archivo", "size"), verificadas=("ok", "sum"))
    print("\n" + t.to_string())
    malas = V[V.existe & (V.coincide == False)] if not args.rapido else V.iloc[0:0]
    if len(malas):
        print(f"\nAVISO: {len(malas)} archivos existen pero su huella no coincide con la de la lista (ver verificacion_dataset.csv).")

    # sobrantes: archivos de imagen en las carpetas de originales que no estan en el manifiesto
    esperados = set(zip(M.carpeta_raw, M.archivo))
    sobrantes = [p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() in EXTS
                 and (p.parent.name, p.name) not in esperados]
    print(f"\nArchivos que no estan en la lista dentro de {raw.name}/: {len(sobrantes)}")
    if sobrantes and args.apartar_sobrantes:
        destino = raw.parent / "originales_fuera_del_manifiesto"
        for p in sobrantes:
            d = destino / p.relative_to(raw)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(d))
        print(f"   movidos a {destino}")
    elif sobrantes:
        print("   Use --apartar-sobrantes para moverlos fuera de originales/ antes de ejecutar 01_extraer.py.")

    total = int(ok.sum())
    print(f"\nTotal verificadas: {total} de {len(M)} ({100 * total / len(M):.1f} %)")
    sys.exit(0 if total == len(M) else 1)


if __name__ == "__main__":
    main()
