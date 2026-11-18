#!/usr/bin/env python3
"""Paso 9: figuras con fotografias de ejemplo para el articulo.

  fig05_etapas_enmascarado  (Figura 5) una fotografia a traves del flujo: deteccion, recorte y las dos versiones
                        de la prueba de enmascarado (solo ave / solo fondo)
  fig08_ejemplos_causas     (Figura 8) ejemplos de cada resultado del curador (sin ave, ave pequena, borrosa,
                        subexpuesta, duplicada con la imagen que se conservo, aceptada)

Solo usa fotografias de iNaturalist cuya licencia permite republicarlas (CC0 y CC BY), segun la licencia
registrada en datos/imagenes.csv (comun.fotografias_publicables). Escribe ademas los creditos de las
fotografias usadas, que deben citarse en el pie de figura o en los agradecimientos.

Uso:  python 09_figuras_ejemplos.py                 (--idioma en para la version en ingles)
      python 09_figuras_ejemplos.py --semilla 3     (otra seleccion de fotografias)
No necesita GPU ni PyTorch.
"""
import argparse
import importlib
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from comun import cargar_config, fotografias_publicables

ext = importlib.import_module("01_extraer")

GRIS = (124, 116, 104)        # color medio de ImageNet (RGB): el relleno de la prueba de enmascarado
TX = {
    "es": dict(completa="Fotografía y caja del detector", recorte="Recorte del ave", solo_ave="solo ave", solo_fondo="solo fondo", v_rec="Recorte", v_comp="Foto completa",
               conservada="conservada", eliminada="eliminada (duplicada)",
               causas={"sin_ave": "Sin ave\ndetectada", "area_pequena": "Ave\ndemasiado\npequeña", "borrosa": "Desenfocada",
                       "oscura": "Subexpuesta", "duplicado": "Duplicada", "aceptada": "Aceptada"},
               conf="conf.", area="área", nit="nitidez", bri="brillo", ham="Hamming"),
    "en": dict(completa="Photograph and detector box", recorte="Crop of the bird", solo_ave="bird only", solo_fondo="background only", v_rec="Crop", v_comp="Full photo",
               conservada="kept", eliminada="removed (duplicate)",
               causas={"sin_ave": "No bird\ndetected", "area_pequena": "Bird\ntoo small", "borrosa": "Out of focus",
                       "oscura": "Underexposed", "duplicado": "Duplicate", "aceptada": "Accepted"},
               conf="conf.", area="area", nit="sharpness", bri="brightness", ham="Hamming"),
}


# --------------------------------------------------------------------------- licencias (datos/imagenes.csv)
class Permitidas:
    """Decide si una fotografia se puede usar y recuerda las usadas para los creditos.

    La licencia, el autor y la atribucion se toman de datos/imagenes.csv. Antes se consultaba la API de iNaturalist
    con el numero del nombre de archivo, pero en las fotografias guardadas con numero de FOTO ese numero no es el de la
    observacion y la consulta devolvia la licencia y el autor de otra observacion."""

    def __init__(self, verificar):
        self.verificar = verificar
        self.usadas = {}
        self.info = fotografias_publicables()

    def filtrar(self, filas, cuantas, rng):
        """Hasta 'cuantas' filas utilizables, tomadas al azar de 'filas'."""
        filas = list(filas)
        rng.shuffle(filas)
        if not self.verificar:
            return filas[:cuantas]
        return [f for f in filas if f["archivo"] in self.info.index][:cuantas]

    def usar(self, fila):
        i = self.info.loc[fila["archivo"]] if fila["archivo"] in self.info.index else {}
        self.usadas[fila["archivo"]] = {"clase": fila["clase"], "archivo": fila["archivo"], "url": i.get("url_referencia", ""),
                                        "usuario": i.get("autor", ""), "licencia": i.get("licencia", "SIN VERIFICAR"),
                                        "atribucion": i.get("atribucion", "")}


# --------------------------------------------------------------------------- imagenes
def leer_rgb(ruta):
    img = ext.leer_imagen(str(ruta))
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def caja_en_completa(f, img):
    e = max(img.shape[:2]) / max(f["ancho"], f["alto"])
    return [f[k] * e for k in ("x1", "y1", "x2", "y2")]


def caja_en_recorte(f, img):
    """Coordenadas de la caja del ave dentro del recorte guardado (misma geometria que 01_extraer.py)."""
    falsa = np.zeros((int(f["alto"]), int(f["ancho"]), 1), np.uint8)
    _, lado, _, (ox, oy) = ext.recorte_cuadrado(falsa, (f["x1"], f["y1"], f["x2"], f["y2"]), CFG["recorte"]["padding"])
    e = img.shape[0] / lado
    return [(f["x1"] - ox) * e, (f["y1"] - oy) * e, (f["x2"] - ox) * e, (f["y2"] - oy) * e]


def enmascarar(img, caja, dejar):
    x1, y1, x2, y2 = [int(round(v)) for v in caja]
    x1, y1 = max(0, x1), max(0, y1)
    if dejar == "ave":
        out = np.empty_like(img); out[:] = GRIS
        out[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    else:
        out = img.copy(); out[y1:y2, x1:x2] = GRIS
    return out


def mostrar(ax, img, titulo="", caja=None, pie="", color="white"):
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if titulo:
        ax.set_title(titulo, fontsize=8.5, pad=4)
    if caja is not None:
        x1, y1, x2, y2 = caja
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1.6))
    if pie:
        ax.set_xlabel(pie, fontsize=7, labelpad=2)


def guardar(fig, carpeta, nombre):
    for e in ("png", "pdf"):
        fig.savefig(carpeta / f"{nombre}.{e}", dpi=220, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"  -> {carpeta / nombre}.png")


# --------------------------------------------------------------------------- figura 8: una foto por las etapas
def figura_etapas(df, perm, t, rng, salida, n=2):
    # una sola ave detectada: con varias, el enmascarado tapa solo la de mayor confianza y la figura confunde
    cand = df[(df["causa"] == "aceptada") & (df["conf"] >= 0.8) & df["area_ratio"].between(0.08, 0.35) & (df["n_aves"] == 1)]
    filas = perm.filtrar([f for _, f in cand.iterrows()], n, rng)
    if not filas:
        print("AVISO: no hay fotografias utilizables para la figura de etapas"); return
    fig, ejes = plt.subplots(len(filas), 6, figsize=(11.5, 2.15 * len(filas)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.33, 1, 1, 1, 1.33, 1.33]})
    for i, f in enumerate(filas):
        comp, rec = leer_rgb(DATA / f["ruta_completa"]), leer_rgb(DATA / f["ruta_recorte"])
        cc, cr = caja_en_completa(f, comp), caja_en_recorte(f, rec)
        tit = (lambda s: s if i == 0 else "")
        mostrar(ejes[i][0], comp, tit(t["completa"]), cc, f"{t['conf']} {f['conf']:.2f} · {t['area']} {100 * f['area_ratio']:.0f} %")
        mostrar(ejes[i][1], rec, tit(t["recorte"]), None, f"{t['nit']} {f['nitidez']:.0f} · {t['bri']} {f['brillo_ave_p90']:.0f}")
        mostrar(ejes[i][2], enmascarar(rec, cr, "ave"), tit(f"{t['v_rec']}:\n{t['solo_ave']}"))
        mostrar(ejes[i][3], enmascarar(rec, cr, "fondo"), tit(f"{t['v_rec']}:\n{t['solo_fondo']}"))
        mostrar(ejes[i][4], enmascarar(comp, cc, "ave"), tit(f"{t['v_comp']}:\n{t['solo_ave']}"))
        mostrar(ejes[i][5], enmascarar(comp, cc, "fondo"), tit(f"{t['v_comp']}:\n{t['solo_fondo']}"))
        ejes[i][0].set_ylabel(f["clase"].capitalize(), fontsize=7.5, style="italic")
        perm.usar(f)
    fig.subplots_adjust(wspace=0.06, hspace=0.22)
    guardar(fig, salida, "fig05_etapas_enmascarado")


# --------------------------------------------------------------------------- figura 9: ejemplos por causa
def figura_causas(df, perm, t, rng, salida, por_fila=4):
    orden = ["sin_ave", "area_pequena", "borrosa", "oscura", "duplicado", "aceptada"]
    por_archivo = {(f["clase"], f["archivo"]): f for _, f in df.iterrows()}
    filas_fig = []
    for causa in orden:
        # una sola fotografia por grupo de casi-duplicados, para no mostrar dos veces la misma escena
        cand = [f for _, f in df[df["causa"] == causa].drop_duplicates("grupo_dup").iterrows()] if causa != "duplicado" \
            else [f for _, f in df[df["causa"] == causa].iterrows()]
        if causa == "duplicado":
            # solo pares completos: la eliminada y la que se conservo, ambas utilizables
            cand = [f for f in cand if (f["clase"], f["ref_duplicado"]) in por_archivo]
            elegidas = []
            for f in perm.filtrar(cand, por_fila * 4, rng):
                ref = por_archivo[(f["clase"], f["ref_duplicado"])]
                if perm.filtrar([ref], 1, rng):
                    elegidas.append((ref, f))
                if len(elegidas) == por_fila // 2:
                    break
            if elegidas:
                filas_fig.append((causa, elegidas))
        else:
            elegidas = perm.filtrar(cand, por_fila, rng)
            if elegidas:
                filas_fig.append((causa, elegidas))
            else:
                print(f"AVISO: sin fotografias utilizables para '{causa}'")
    if not filas_fig:
        return
    fig, ejes = plt.subplots(len(filas_fig), por_fila, figsize=(2.05 * por_fila + 0.9, 2.3 * len(filas_fig)), squeeze=False)
    for i, (causa, elegidas) in enumerate(filas_fig):
        for ax in ejes[i]:
            ax.axis("off")
        if causa == "duplicado":
            celdas = []
            for ref, dup in elegidas:
                # se muestra la distancia que causo el enlace: la de la foto completa o, si esa supera el umbral, la del recorte
                if dup["hamming_ref_global"] <= CFG["filtros"]["hamming_global"] or dup["hamming_ref_recorte"] < 0:
                    dist = f"{t['ham']} {int(dup['hamming_ref_global'])}"
                else:
                    dist = f"{t['ham']} ({t['v_rec'].lower()}) {int(dup['hamming_ref_recorte'])}"
                celdas += [(ref, t["conservada"], "#1a7f37"), (dup, f"{t['eliminada']}\n{dist}", "#b42318")]
        else:
            celdas = [(f, None, None) for f in elegidas]
        for j, (f, rotulo, color) in enumerate(celdas[:por_fila]):
            ax = ejes[i][j]; ax.axis("on")
            con_recorte = isinstance(f["ruta_recorte"], str) and f["ruta_recorte"] != ""
            if causa in ("sin_ave", "area_pequena", "duplicado") or not con_recorte:
                img = leer_rgb(DATA / f["ruta_completa"])
                caja = caja_en_completa(f, img) if causa == "area_pequena" and con_recorte else None
            else:
                img, caja = leer_rgb(DATA / f["ruta_recorte"]), None
            if rotulo:
                pie = rotulo
            elif causa == "sin_ave":
                pie = f"{t['conf']} {0 if pd.isna(f['conf']) else f['conf']:.2f}"
            elif causa == "area_pequena":
                pie = f"{t['area']} {100 * f['area_ratio']:.1f} %"
            elif causa == "oscura":
                pie = f"{t['bri']} {f['brillo_ave_p90']:.0f}"
            else:
                pie = f"{t['nit']} {f['nitidez']:.0f}"
            mostrar(ax, img, "", caja, pie, color="#ffd400")
            if color:
                ax.xaxis.label.set_color(color)
            perm.usar(f)
        ejes[i][0].axis("on")
        ejes[i][0].set_ylabel(t["causas"][causa], fontsize=9, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)
    fig.subplots_adjust(wspace=0.05, hspace=0.28)
    guardar(fig, salida, "fig08_ejemplos_causas")


def main():
    global CFG, DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--idioma", default="es", choices=["es", "en"])
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--sin-verificar-licencia", action="store_true",
                    help="usa cualquier fotografia sin consultar su licencia (solo para uso interno, NO para publicar)")
    args = ap.parse_args()
    CFG = cargar_config(args.config)
    DATA = Path(CFG["data_out"])
    res = Path(CFG["resultados"])
    salida = res / ("figuras" if args.idioma == "es" else "figuras_en")
    salida.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(res / "splits.csv")
    perm = Permitidas(not args.sin_verificar_licencia)
    if perm.verificar:
        print("Licencias tomadas de datos/imagenes.csv (se aceptan CC0 y CC BY)")
    else:
        print("AVISO: sin verificar licencias. Estas figuras no deben publicarse.")
    t = TX[args.idioma]
    figura_etapas(df, perm, t, random.Random(args.semilla), salida)
    figura_causas(df, perm, t, random.Random(args.semilla + 1), salida)

    if perm.usadas:
        cred = pd.DataFrame(perm.usadas.values()).sort_values(["clase", "archivo"])
        cred.to_csv(salida / "creditos_figuras_ejemplos.csv", index=False)
        print(f"  -> {salida / 'creditos_figuras_ejemplos.csv'}  ({len(cred)} fotografias)")
        if perm.verificar:
            print("\nCreditos (copiar al pie de figura o a los agradecimientos):")
            for _, c in cred.iterrows():
                print(f"  {c['clase'].capitalize()}: {c['atribucion']}  {c['url']}")


if __name__ == "__main__":
    main()
