#!/usr/bin/env python3
"""Hojas de contacto para calibrar umbrales mirando las imagenes (y para las figuras del articulo).
Lee resultados/splits.csv y escribe mosaicos JPG en resultados/hojas/:
  nitidez.jpg      recortes ordenados de menos a mas nitidos alrededor del umbral
  brillo.jpg       recortes oscuros: rechazados vs rescatados por confianza
  brillo_recuperadas.jpg  fotos que el criterio anterior de brillo rechazaba y el nuevo conserva
  duplicados.jpg   pares de vecinos mas cercanos, ordenados por distancia de Hamming
  sin_ave.jpg      fotos completas donde no se detecto ave
  clase_<X>.jpg    todos los recortes de una especie con su veredicto   (--clase "POGONOTRICCUS LANYONI")
Borde verde = aceptada; rojo = rechazada; amarillo = rescatada por confianza; gris = duplicada.

Uso:  python 05_hojas_contacto.py   [--clase "NOMBRE"]   [--semilla 0]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from comun import cargar_config, hamming_matriz

LADO, COLS = 176, 8
VERDE, ROJO, AMARILLO, GRIS = (80, 200, 80), (60, 60, 230), (0, 210, 240), (150, 150, 150)


def tesela(ruta, texto, color):
    img = cv2.imdecode(np.fromfile(str(ruta), dtype=np.uint8), cv2.IMREAD_COLOR) if Path(ruta).is_file() else None
    lienzo = np.full((LADO + 34, LADO, 3), 255, np.uint8)
    if img is not None:
        h, w = img.shape[:2]
        e = LADO / max(h, w)
        img = cv2.resize(img, (max(1, int(w * e)), max(1, int(h * e))), interpolation=cv2.INTER_AREA)
        y0, x0 = (LADO - img.shape[0]) // 2, (LADO - img.shape[1]) // 2
        lienzo[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    cv2.rectangle(lienzo, (1, 1), (LADO - 2, LADO - 2), color, 4)
    for i, linea in enumerate(texto[:2]):
        cv2.putText(lienzo, linea[:26], (3, LADO + 13 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
    return lienzo


def mosaico(teselas, destino, cols=COLS):
    if not teselas:
        print(f"  (sin imagenes para {destino.name})")
        return
    filas = []
    for i in range(0, len(teselas), cols):
        fila = teselas[i:i + cols]
        fila += [np.full_like(teselas[0], 255)] * (cols - len(fila))
        filas.append(np.hstack(fila))
    hoja = np.vstack(filas)
    ok, buf = cv2.imencode(".jpg", hoja, [cv2.IMWRITE_JPEG_QUALITY, 88])
    buf.tofile(str(destino))
    print(f"  {destino.name}: {len(teselas)} imagenes")


def corto(clase):
    p = clase.split()
    return (p[0][:4] + "." + p[1][:7]) if len(p) > 1 else clase[:12]


def color_de(f):
    if f["causa"] == "aceptada":
        return AMARILLO if f["rescatada_melanica"] else VERDE
    return GRIS if f["causa"] == "duplicado" else ROJO


def muestra_uniforme(d, n):
    if len(d) <= n:
        return d
    return d.iloc[np.linspace(0, len(d) - 1, n).round().astype(int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--clase", default=None)
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    cfg = cargar_config(args.config)
    F = cfg["filtros"]
    res, datos = Path(cfg["resultados"]), Path(cfg["data_out"])
    hojas = res / "hojas"
    hojas.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(res / "splits.csv", dtype={"phash_global": str, "phash_recorte": str})
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    ca = df[df["con_ave"]]

    # --- nitidez: de la mas borrosa hasta 3 veces el umbral
    d = ca[ca["nitidez"] <= 3 * F["nitidez_min"]].sort_values("nitidez")
    mosaico([tesela(datos / f["ruta_recorte"], [f"nit {f['nitidez']:.0f}  lado {f['lado_recorte']:.0f}", corto(f["clase"])],
                    ROJO if f["nitidez"] < F["nitidez_min"] else VERDE)
             for _, f in muestra_uniforme(d, 64).iterrows()], hojas / "nitidez.jpg")

    # --- brillo: todo lo que queda por debajo del umbral estandar (rechazado o rescatado) y un poco por encima
    d = ca[ca["brillo_ave_p90"] <= F["brillo_min"] + 30].sort_values("brillo_ave_p90")
    mosaico([tesela(datos / f["ruta_recorte"], [f"p90 {f['brillo_ave_p90']:.0f} c{f['conf']:.2f} p35 {f['brillo_p35']:.0f}", corto(f["clase"])],
                    ROJO if f["oscura"] else (AMARILLO if f["rescatada_melanica"] else VERDE))
             for _, f in muestra_uniforme(d, 64).iterrows()], hojas / "brillo.jpg")

    # --- fotos que el criterio anterior (percentil 35 del recorte) rechazaba y el nuevo conserva
    # Esta hoja se publica (figura del articulo): solo fotografias que ademas pasaron todos los filtros (curadas), con
    # una sola ave detectada y con licencia que permite republicarlas (iNaturalist CC0 o CC BY, segun datos/imagenes.csv)
    lista = pd.read_csv(Path(__file__).resolve().parent / "datos" / "imagenes.csv")
    lista = lista[(lista["fuente"] == "iNaturalist") & lista["licencia"].isin(["cc0", "cc-by"])].set_index("archivo_estudio")
    d = ca[ca["oscura_criterio_p35"] & ~ca["oscura"] & ca["curada"] & (ca["n_aves"] == 1) & ca["archivo"].isin(lista.index)]
    d = d.sample(min(len(d), 16), random_state=args.semilla).sort_values("brillo_p35")
    mosaico([tesela(datos / f["ruta_recorte"], [f"p35 {f['brillo_p35']:.0f} -> p90 ave {f['brillo_ave_p90']:.0f}", corto(f["clase"])], VERDE)
             for _, f in d.iterrows()], hojas / "brillo_recuperadas.jpg")
    cred = lista.loc[d["archivo"], ["autor", "licencia", "atribucion", "url_referencia"]].reset_index()
    cred.insert(0, "clase", d["clase"].values)
    cred.to_csv(hojas / "creditos_brillo_recuperadas.csv", index=False)

    # --- duplicados: cada foto con su vecina mas cercana (pHash global), hasta distancia 16
    pares = []
    for clase, sub in df.groupby("clase"):
        sub = sub.reset_index(drop=True)
        h = np.array([int(x, 16) for x in sub["phash_global"]], dtype=np.uint64)
        if len(h) < 2:
            continue
        m = hamming_matriz(h, h).astype(np.int16)
        np.fill_diagonal(m, 99)
        j = m.argmin(axis=1)
        for i in range(len(sub)):
            if i < j[i] or j[j[i]] != i:                      # evitar repetir el par
                if m[i, j[i]] <= 16:
                    pares.append((int(m[i, j[i]]), sub.iloc[i], sub.iloc[int(j[i])]))
    rng = np.random.default_rng(args.semilla)
    elegidos = []
    for dist in sorted({p[0] for p in pares}):
        grupo = [p for p in pares if p[0] == dist]
        for k in rng.permutation(len(grupo))[:4]:
            elegidos.append(grupo[k])
    teselas = []
    for dist, a, b in elegidos:
        mismo = a["grupo_dup"] == b["grupo_dup"]
        for f in (a, b):
            teselas.append(tesela(datos / f["ruta_completa"], [f"Hamming {dist}  {'=grupo' if mismo else 'distintos'}", corto(f["clase"])],
                                  GRIS if mismo else VERDE))
    mosaico(teselas, hojas / "duplicados.jpg")

    # --- sin ave
    d = df[~df["con_ave"]]
    d = d.sample(min(len(d), 64), random_state=args.semilla).sort_values("clase")
    mosaico([tesela(datos / f["ruta_completa"], [f"conf {f['conf']:.2f}", corto(f["clase"])], ROJO)
             for _, f in d.iterrows()], hojas / "sin_ave.jpg")

    # --- una especie completa
    if args.clase:
        d = df[df["clase"] == args.clase.upper()]
        d = d.assign(_o=(d["causa"] == "aceptada").astype(int)).sort_values(["_o", "causa", "nitidez"]).head(120)   # rechazadas primero
        t = []
        for _, f in d.iterrows():
            ruta = datos / (f["ruta_recorte"] or f["ruta_completa"])
            nit = f"nit {f['nitidez']:.0f}" if f["ruta_recorte"] else ""
            t.append(tesela(ruta, [f["causa"], f"{nit} c{f['conf']:.2f}"], color_de(f)))
        mosaico(t, hojas / f"clase_{args.clase.upper().replace(' ', '_')}.jpg")

    print(f"Hojas en {hojas}")


if __name__ == "__main__":
    main()
