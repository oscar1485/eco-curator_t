#!/usr/bin/env python3
"""Paso 0c: fotografias de Macaulay Library (8.702 en la lista), por la via oficial.

Macaulay Library (Cornell Lab of Ornithology) no permite descargar fotografias de otros autores desde su web; las
entrega para investigacion mediante una solicitud a su mesa de ayuda con la lista de numeros de catalogo (ML).
Por eso este paso NO descarga nada. Tiene dos partes:

1) Preparar la solicitud
     python 00c_macaulay.py --preparar-solicitud
   Escribe resultados/solicitud_macaulay/:
     catalogo_ML.csv                    numeros de catalogo de la lista (ml_catalogo, especie)
     texto_solicitud_ES.txt / _EN.txt   texto para pegar en la solicitud (completar nombre, afiliacion y correo)
   Enviarla en https://support.ebird.org -> Submit a ticket -> tema "The Macaulay Library (Media Requests)".

2) Importar lo que envie Macaulay Library
     python 00c_macaulay.py --importar CARPETA_RECIBIDA
   El numero ML se toma del nombre de cada archivo recibido. Si es de la lista, la imagen se copia a
   originales/<especie>/ml_<N>.jpg. Si la lista tiene huella para esa fotografia, se exige que coincida
   (Hamming <= 6); si no la tiene, se acepta por numero y se anota la huella calculada en
   resultados/macaulay_importacion.csv.
"""
import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from comun_dataset import EXTS, UMBRAL_HASH, Registro, cargar_config, hamming, leer_manifiesto, phash_archivo, ruta

TEXTO = {
"ES": """Tema: The Macaulay Library (Media Requests)

Nombre: [COMPLETAR]
Afiliación: [COMPLETAR]
Correo: [COMPLETAR]

Solicito acceso, para investigación sin fines comerciales, a {n} fotografías de Macaulay Library de {especies} especies de
aves endémicas de Colombia, cuyos números de catálogo van en el archivo adjunto catalogo_ML.csv.

Uso previsto: reproducir el estudio «Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on
What a Fine-Grained Classifier Learns», que evalúa cómo la curación de imágenes (detección y recorte del ave, filtros de
calidad y eliminación de duplicados) cambia lo que aprende un clasificador de especies. Las fotografías se usarán solo
para entrenar y evaluar modelos; no se redistribuirán ni se publicarán. En las publicaciones se citará a Macaulay
Library y al autor de cada fotografía.

Gracias.
""",
"EN": """Topic: The Macaulay Library (Media Requests)

Name: [TO COMPLETE]
Affiliation: [TO COMPLETE]
Email: [TO COMPLETE]

I request access, for non-commercial research, to {n} Macaulay Library photographs of {especies} bird species endemic
to Colombia, whose catalog numbers are listed in the attached file catalogo_ML.csv.

Intended use: to reproduce the study "Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on
What a Fine-Grained Classifier Learns", which evaluates how image curation (bird detection and cropping, quality filters
and duplicate removal) changes what a species classifier learns. The photographs will be used only to train and evaluate
models; they will not be redistributed or published. Publications will credit the Macaulay Library and the contributor
of each photograph.

Thank you.
""",
}


def preparar(M, res):
    carpeta = res / "solicitud_macaulay"
    carpeta.mkdir(parents=True, exist_ok=True)
    A = M[M.fuente == "Macaulay Library"]
    T = A[["id_origen", "especie"]].rename(columns={"id_origen": "ml_catalogo"}).sort_values(["especie", "ml_catalogo"])
    T.to_csv(carpeta / "catalogo_ML.csv", index=False, encoding="utf-8")
    for k in ("ES", "EN"):
        (carpeta / f"texto_solicitud_{k}.txt").write_text(TEXTO[k].format(n=len(T), especies=T.especie.nunique()),
                                                        encoding="utf-8")
    print(f"Solicitud preparada: {len(T)} numeros de catalogo de {T.especie.nunique()} especies en {carpeta / 'catalogo_ML.csv'}")
    print("Enviela en https://support.ebird.org (Submit a ticket -> tema 'The Macaulay Library (Media Requests)'),")
    print("adjuntando catalogo_ML.csv y pegando el texto de texto_solicitud_ES.txt o _EN.txt.")


def importar(M, carpeta_recibida, raw, res, copiar=True):
    archivos = [p for p in Path(carpeta_recibida).rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    print(f"Archivos recibidos: {len(archivos)} en {carpeta_recibida}")
    A = M[M.fuente == "Macaulay Library"].drop_duplicates("id_origen").set_index("id_origen")
    filas = []
    for k, p in enumerate(archivos, 1):
        m = re.search(r"(\d{4,})", p.stem)
        ml = m.group(1) if m else ""
        h = phash_archivo(p)
        fila = {"recibido": str(p), "ml_catalogo": ml, "phash": h or "", "hamming": ""}
        if h is None:
            fila["estado"] = "ilegible"
        elif ml not in A.index:
            fila["estado"] = "no_esta_en_la_lista"
        else:
            r = A.loc[ml]
            fila.update(especie=r.especie, archivo=r.archivo)
            ok = True
            if r.phash_global:
                fila["hamming"] = hamming(h, r.phash_global)
                ok = fila["hamming"] <= UMBRAL_HASH
            if ok:
                destino = raw / r.carpeta_raw / r.archivo
                destino.parent.mkdir(parents=True, exist_ok=True)
                (shutil.copy2 if copiar else shutil.move)(p, destino)
                fila["estado"] = "importada" if r.phash_global else "importada_sin_huella_de_referencia"
            else:
                fila["estado"] = "huella_distinta"
        filas.append(fila)
        if k % 500 == 0:
            print(f"   {k}/{len(archivos)}", flush=True)
    T = pd.DataFrame(filas)
    f = res / "macaulay_importacion.csv"
    previo = pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else pd.DataFrame()
    pd.concat([previo, T.astype(str)]).drop_duplicates("recibido", keep="last").to_csv(f, index=False, encoding="utf-8")
    print("Resultado:", T.estado.value_counts().to_dict() if len(T) else {})
    total = sum((raw / r.carpeta_raw / r.archivo).exists() for r in M[M.fuente == "Macaulay Library"].itertuples())
    print(f"Fotografias de Macaulay Library de la lista en disco: {total} de {int((M.fuente == 'Macaulay Library').sum())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preparar-solicitud", action="store_true")
    g.add_argument("--importar", metavar="CARPETA")
    ap.add_argument("--mover", action="store_true", help="mueve los archivos recibidos en lugar de copiarlos")
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    raw, res = ruta(cfg["raw_root"]), ruta(cfg["resultados"])
    res.mkdir(parents=True, exist_ok=True)
    sys.stdout = Registro(res / "macaulay.log")
    print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} | {' '.join(sys.argv[1:])} =====")
    M = leer_manifiesto(cfg)
    if args.preparar_solicitud:
        preparar(M, res)
    else:
        importar(M, args.importar, raw, res, copiar=not args.mover)


if __name__ == "__main__":
    main()
