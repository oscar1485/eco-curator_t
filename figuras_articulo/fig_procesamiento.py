"""Figura: qué se le hace a una fotografía, de la original a la entrada de la red (ES y EN)."""
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from PIL import Image, ImageEnhance, ImageOps

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from fuente import FAMILIA  # registra Inter con sus pesos (negrita incluida)
AZ, ROJO, VERDE, TENUE = "#1f4e79", "#a93226", "#2e6b3a", "#555555"

import os
from pathlib import Path

import pandas as pd

# fotografia de ejemplo (iNaturalist, CC BY): se leen la original, las dos versiones guardadas y sus medidas
ARCHIVO = os.environ.get("ECO_FOTO_EJEMPLO", "inat_280066105.jpg")
REPO, DATA, RES = Path(os.environ["ECO_REPO"]), Path(os.environ["ECO_DATA"]), Path(os.environ["ECO_RES"])
_f = pd.read_csv(RES / "splits.csv").set_index("archivo").loc[ARCHIVO]
ORIG = Image.open(REPO / "originales" / _f["carpeta_raw"] / ARCHIVO).convert("RGB")
COMP = Image.open(DATA / _f["ruta_completa"]).convert("RGB")
REC = Image.open(DATA / _f["ruta_recorte"]).convert("RGB")
W, H = ORIG.size
X1, Y1, X2, Y2, CONF = (float(_f[k]) for k in ("x1", "y1", "x2", "y2", "conf"))
LADO = int(_f["lado_recorte"])
PH_G, PH_R = _f["phash_global"], _f["phash_recorte"]
NIT, BRI = round(float(_f["nitidez"])), round(float(_f["brillo_ave_p90"]))


def desplaz(c, largo, lado):
    if lado >= largo:
        return -((lado - largo) // 2)
    return min(max(int(round(c - lado / 2)), 0), largo - lado)


OX, OY = desplaz((X1 + X2) / 2, W, LADO), desplaz((Y1 + Y2) / 2, H, LADO)


def rrc(img, rng, n=224):
    w, h = img.size
    m = min(w, h)
    out = img.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((n, n), Image.BILINEAR)
    for _ in range(10):
        a = w * h * rng.uniform(0.5, 1.0)
        r = np.exp(rng.uniform(np.log(0.8), np.log(1.25)))
        cw, ch = int(round(np.sqrt(a * r))), int(round(np.sqrt(a / r)))
        if 0 < cw <= w and 0 < ch <= h:
            x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
            out = img.crop((x, y, x + cw, y + ch)).resize((n, n), Image.BILINEAR)
            break
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
    for E in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        out = E(out).enhance(rng.uniform(0.8, 1.2))
    return out


def centro(img, n=224):
    w, h = img.size
    e = round(n * 256 / 224) / min(w, h)
    r = img.resize((round(w * e), round(h * e)), Image.BILINEAR)
    w2, h2 = r.size
    x, y = round((w2 - n) / 2), round((h2 - n) / 2)
    return r.crop((x, y, x + n, y + n)), (x / e, y / e, n / e)


def bits(hexa):
    v = int(hexa, 16)
    return np.array([(v >> (63 - i)) & 1 for i in range(64)]).reshape(8, 8)


def limpio(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def figura(es, ruta):
    T = dict(
        es=dict(t1="CURACIÓN (una vez, se guarda)", t2="ENTRADA DE LA RED (al cargar cada imagen, no se guarda)",
                a=f"1 · Original {W} × {H} px\ndetección YOLOv8m (conf. {CONF:.2f})",
                a2="caja del ave · - - recorte cuadrado (+10 %)",
                b="2 · Versiones guardadas", bc=f"completa\n{COMP.size[0]} × {COMP.size[1]}\n(foto entera reducida)",
                br=f"recorte\n{LADO} × {LADO}\n(no se amplía)",
                c="3 · Medidas sobre el recorte\na 256 × 256 en grises",
                c2=f"nitidez (var. Laplaciano) {NIT} ≥ 60 ✓\nbrillo (p90 en la caja) {BRI} ≥ 70 ✓",
                d="4 · Huellas pHash (64 bits)", dg="completa", dr="recorte",
                e="Entrenamiento: recorte aleatorio (50–100 % del área), volteo y color ±20 %",
                eA="A, E · foto completa", eC="B, C, D · recorte",
                f="Validación y prueba", fA="A, E · lado corto a 256,\ncentro de 224 × 224", fC="B, C, D · recorte\nentero a 224 × 224",
                pie="Todas las entradas: 224 × 224 px, normalizadas con la media y la desviación de ImageNet"),
        en=dict(t1="CURATION (once, stored)", t2="NETWORK INPUT (when each image is loaded, not stored)",
                a=f"1 · Original {W} × {H} px\nYOLOv8m detection (conf. {CONF:.2f})",
                a2="bird box · - - square crop (+10%)",
                b="2 · Stored versions", bc=f"full\n{COMP.size[0]} × {COMP.size[1]}\n(whole photo, downscaled)",
                br=f"crop\n{LADO} × {LADO}\n(not upscaled)",
                c="3 · Measures on the crop\nat 256 × 256 grayscale",
                c2=f"sharpness (Laplacian var.) {NIT} ≥ 60 ✓\nbrightness (p90 in box) {BRI} ≥ 70 ✓",
                d="4 · pHash fingerprints (64 bits)", dg="full", dr="crop",
                e="Training: random resized crop (50–100% of area), flip and color ±20%",
                eA="A, E · full photo", eC="B, C, D · crop",
                f="Validation and test", fA="A, E · short side to 256,\ncenter 224 × 224", fC="B, C, D · whole crop\nresized to 224 × 224",
                pie="All inputs: 224 × 224 px, normalized with the ImageNet mean and standard deviation"))["es" if es else "en"]
    fig = plt.figure(figsize=(13.5, 8.2))
    fig.text(0.01, 0.975, T["t1"], fontsize=12.5, fontweight="bold", color=AZ, va="top")
    fig.text(0.01, 0.47, T["t2"], fontsize=12.5, fontweight="bold", color=AZ, va="top")

    # 1 original
    ax = fig.add_axes([0.01, 0.52, 0.30, 0.40]); limpio(ax)
    ax.imshow(ORIG)
    ax.add_patch(Rectangle((X1, Y1), X2 - X1, Y2 - Y1, fill=False, ec="#ffd400", lw=2.2))
    ax.add_patch(Rectangle((OX, OY), LADO, LADO, fill=False, ec="white", lw=1.8, ls="--"))
    ax.set_title(T["a"], fontsize=9.5, loc="left")
    ax.set_xlabel(T["a2"], fontsize=8.3, color=TENUE)

    # 2 versiones guardadas
    ax = fig.add_axes([0.33, 0.62, 0.13, 0.22]); limpio(ax); ax.imshow(COMP); ax.set_xlabel(T["bc"], fontsize=8.3)
    ax.set_title(T["b"], fontsize=9.5, loc="left")
    ax = fig.add_axes([0.47, 0.62, 0.10, 0.22]); limpio(ax); ax.imshow(REC); ax.set_xlabel(T["br"], fontsize=8.3)

    # 3 medidas
    g = REC.convert("L").resize((256, 256), Image.BILINEAR)
    ax = fig.add_axes([0.60, 0.58, 0.14, 0.30]); limpio(ax); ax.imshow(g, cmap="gray")
    e = 256 / LADO
    ax.add_patch(Rectangle(((X1 - OX) * e, (Y1 - OY) * e), (X2 - X1) * e, (Y2 - Y1) * e, fill=False, ec="#ffd400", lw=1.8))
    ax.set_title(T["c"], fontsize=9.5, loc="left")
    ax.set_xlabel(T["c2"], fontsize=8.3, color=VERDE)

    # 4 pHash
    for k, (hx, et) in enumerate(((PH_G, T["dg"]), (PH_R, T["dr"]))):
        ax = fig.add_axes([0.78 + k * 0.105, 0.63, 0.09, 0.15]); limpio(ax)
        ax.imshow(bits(hx), cmap="Greys", vmin=0, vmax=1)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#999999")
        ax.set_xlabel(f"{et}\n{hx}", fontsize=7.6, family="DejaVu Sans Mono")
        if k == 0:
            ax.set_title(T["d"], fontsize=9.5, loc="left")

    # entrenamiento
    rng = random.Random(3)
    fig.text(0.01, 0.415, T["e"], fontsize=9.5)
    for k in range(3):
        ax = fig.add_axes([0.01 + k * 0.09, 0.14, 0.082, 0.23]); limpio(ax); ax.imshow(rrc(COMP, rng))
        if k == 1:
            ax.set_xlabel(T["eA"], fontsize=8.5)
    for k in range(3):
        ax = fig.add_axes([0.30 + k * 0.09, 0.14, 0.082, 0.23]); limpio(ax); ax.imshow(rrc(REC, rng))
        if k == 1:
            ax.set_xlabel(T["eC"], fontsize=8.5)
    # evaluacion
    fig.text(0.60, 0.415, T["f"], fontsize=9.5)
    c224, (cx, cy, cl) = centro(COMP)
    ax = fig.add_axes([0.60, 0.14, 0.15, 0.23]); limpio(ax); ax.imshow(COMP)
    ax.add_patch(Rectangle((cx, cy), cl, cl, fill=False, ec="white", lw=1.8, ls="--"))
    ax.set_xlabel(T["fA"], fontsize=8.3)
    ax = fig.add_axes([0.755, 0.14, 0.082, 0.23]); limpio(ax); ax.imshow(c224)
    ax.set_xlabel("224 × 224", fontsize=8.3)
    ax = fig.add_axes([0.875, 0.14, 0.082, 0.23]); limpio(ax); ax.imshow(REC.resize((224, 224), Image.BILINEAR))
    ax.set_xlabel(T["fC"], fontsize=8.3)
    fig.text(0.5, 0.03, T["pie"], ha="center", fontsize=9.5, color=TENUE, style="italic")
    fig.savefig(ruta, dpi=220, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    for es in (True, False):
        figura(es, f"fig_procesamiento_{'es' if es else 'en'}.png")
