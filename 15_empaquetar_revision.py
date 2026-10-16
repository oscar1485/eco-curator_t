#!/usr/bin/env python
"""Paso 15: arma un paquete de datos para la revision del articulo (acceso restringido, no se publica).

Reune, en una carpeta ordenada y con sumas SHA-256, todo lo que un revisor necesita para ver con que imagenes se
entreno y evaluo cada condicion:

  <destino>/
    LEEME.txt                       que contiene cada carpeta y como se genero (resumen de FLUJO_DE_IMAGENES.md)
    tablas/                         manifiesto.csv, splits.csv, resumen_filtros.csv, resumen_condiciones.csv,
                                    pares_duplicados.csv, diagnostico.json, listas/*.csv, config.json, verificacion_datos.json
    completa/<ESPECIE>/<archivo>    fotos reducidas (lado mayor <= 512 px)           [salen de 01_extraer.py]
    recorte/<ESPECIE>/<archivo>     recortes cuadrados del ave                        [salen de 01_extraer.py]
    originales/<ESPECIE>/<archivo>  (solo con --con-originales) fotografias originales
    SHA256SUMS.txt                  suma de cada archivo del paquete (formato de sha256sum -c)
    paquete.csv                     una fila por imagen: archivo, especie, particion, fuente, causa, curada, y en que
                                    condiciones entra (A-E) y como prueba

Uso:
  python 15_empaquetar_revision.py --destino /mnt/c/Users/diaz/Documents/paquete_revision
  python 15_empaquetar_revision.py --destino RUTA --con-originales        (anade los originales; ocupa mucho mas)
  python 15_empaquetar_revision.py --destino RUTA --zip                   (ademas crea RUTA.zip)

Es reanudable (omite lo ya copiado con el mismo tamano). No modifica ningun archivo de origen."""
import argparse
import hashlib
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from comun import CONDICIONES, cargar_config

TABLAS = ["manifiesto.csv", "splits.csv", "resumen_filtros.csv", "resumen_condiciones.csv", "pares_duplicados.csv",
          "diagnostico.json", "extraccion_info.json", "verificacion_datos.json"]

LEEME = """PAQUETE DE DATOS PARA LA REVISION DEL ARTICULO (acceso restringido, no se publica)

Las fotografias pertenecen a sus autores (iNaturalist y Macaulay Library) y se entregan solo para evaluar el articulo.
No se redistribuyen. Se eliminaran al terminar la evaluacion.

Versiones de cada imagen (ver FLUJO_DE_IMAGENES.md en el repositorio):
  originales/  fotografia tal como se descargo (solo si el paquete se creo con --con-originales)
  completa/    original con el lado mayor <= 512 px, sin deformar          (01_extraer.py)
  recorte/     caja del ave (YOLOv8m) + 10 % de margen, cuadrado, <= 512 px (01_extraer.py)
  Entrada a la red: 224 x 224 normalizada; se calcula al cargar cada imagen y no se guarda (03_entrenar.py).

tablas/splits.csv       una fila por foto: especie, medidas, causa de descarte o 'aceptada', grupo de duplicados,
                        particion (train / val / test) y banderas de condicion (con_ave, curada, control_D)
tablas/listas/          la lista de imagenes de cada condicion (A-E) y particion
paquete.csv             lo mismo, una fila por imagen, con la ruta dentro de este paquete
SHA256SUMS.txt          comprobacion de integridad:  sha256sum -c SHA256SUMS.txt
"""


def sha256(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while True:
            b = f.read(bloque)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def copiar(origen, destino):
    """Copia si no existe o cambio de tamano. Devuelve 'copiada', 'ya_estaba' o 'falta'."""
    if not origen.exists():
        return "falta"
    if destino.exists() and destino.stat().st_size == origen.stat().st_size:
        return "ya_estaba"
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name("." + destino.name + ".part")
    shutil.copy2(origen, tmp)
    tmp.replace(destino)
    return "copiada"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--destino", required=True)
    ap.add_argument("--con-originales", action="store_true")
    ap.add_argument("--zip", action="store_true")
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    raw, data_out, res = Path(cfg["raw_root"]), Path(cfg["data_out"]), Path(cfg["resultados"])
    destino = Path(args.destino)
    destino.mkdir(parents=True, exist_ok=True)
    log = open(res / "empaquetar.log", "a", encoding="utf-8")

    def p(t=""):
        print(t); log.write(t + "\n"); log.flush()

    p(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} | {' '.join(sys.argv[1:])} =====")
    df = pd.read_csv(res / "splits.csv", low_memory=False)
    for c in ("ruta_completa", "ruta_recorte"):
        df[c] = df[c].fillna("")
    p(f"Fotos en splits.csv: {len(df)} | data_out: {data_out} | destino: {destino}")

    # 1. tablas
    n_t = 0
    for nombre in TABLAS:
        if (res / nombre).exists():
            copiar(res / nombre, destino / "tablas" / nombre); n_t += 1
    if (res / "listas").exists():
        for f in sorted((res / "listas").glob("*.csv")):
            copiar(f, destino / "tablas" / "listas" / f.name); n_t += 1
    cfg_json = Path(args.config) if args.config else Path(__file__).resolve().parent / "config.json"
    if cfg_json.exists():
        copiar(cfg_json, destino / "tablas" / "config.json"); n_t += 1
    p(f"Tablas copiadas: {n_t}")

    # 2. imagenes
    cuenta = {"completa": {"copiada": 0, "ya_estaba": 0, "falta": 0},
              "recorte": {"copiada": 0, "ya_estaba": 0, "falta": 0},
              "originales": {"copiada": 0, "ya_estaba": 0, "falta": 0}}
    for i, r in enumerate(df.itertuples(index=False), 1):
        if r.ruta_completa:
            cuenta["completa"][copiar(data_out / r.ruta_completa, destino / r.ruta_completa)] += 1
        if r.ruta_recorte:
            cuenta["recorte"][copiar(data_out / r.ruta_recorte, destino / r.ruta_recorte)] += 1
        if args.con_originales:
            cuenta["originales"][copiar(raw / r.carpeta_raw / r.archivo, destino / "originales" / r.clase / r.archivo)] += 1
        if i % 2000 == 0:
            p(f"   {i}/{len(df)}")
    for k, v in cuenta.items():
        if k == "originales" and not args.con_originales:
            continue
        p(f"{k}: copiadas {v['copiada']} | ya estaban {v['ya_estaba']} | faltan {v['falta']}")

    # 3. tabla del paquete: una fila por imagen y en que condiciones entra
    t = pd.DataFrame({"archivo": df.archivo, "especie": df.clase, "fuente": df.archivo.str.startswith("inat_").map(
        {True: "iNaturalist", False: "Macaulay"}), "particion": df.particion, "causa": df.causa,
        "curada": df.curada, "ruta_completa": df.ruta_completa, "ruta_recorte": df.ruta_recorte})
    filtros = {"todas": lambda d: d.index == d.index, "con_ave": lambda d: d.con_ave == True,
               "curada": lambda d: d.curada == True, "control": lambda d: d.control_D == True}
    for cond, (sel, vista) in CONDICIONES.items():
        t[cond] = filtros[sel](df)
    t["en_test_limpio"] = (df.particion == "test") & (df.curada == True)
    t["en_test_completo"] = df.particion == "test"
    t.to_csv(destino / "paquete.csv", index=False)
    p(f"paquete.csv: {len(t)} filas")

    (destino / "LEEME.txt").write_text(LEEME, encoding="utf-8")
    flujo = Path(__file__).resolve().parent / "FLUJO_DE_IMAGENES.md"
    if flujo.exists():
        copiar(flujo, destino / "FLUJO_DE_IMAGENES.md")

    # 4. sumas SHA-256 de todo el paquete
    p("Calculando SHA-256 ...")
    archivos = sorted(f for f in destino.rglob("*") if f.is_file() and f.name != "SHA256SUMS.txt" and not f.name.startswith("."))
    with open(destino / "SHA256SUMS.txt", "w", encoding="utf-8", newline="\n") as out:
        for k, f in enumerate(archivos, 1):
            out.write(f"{sha256(f)}  {f.relative_to(destino).as_posix()}\n")
            if k % 5000 == 0:
                p(f"   {k}/{len(archivos)}")
    p(f"SHA256SUMS.txt: {len(archivos)} archivos")

    if args.zip:
        z = Path(str(destino) + ".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
            for f in archivos + [destino / "SHA256SUMS.txt"]:
                zf.write(f, f.relative_to(destino).as_posix())
        p(f"Zip: {z} ({z.stat().st_size / 1e9:.2f} GB)")
    log.close()


if __name__ == "__main__":
    main()
