import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from fuente import FAMILIA  # registra Inter con sus pesos (negrita incluida)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
T = {
 "es": dict(e1="ETAPA 1 · MEDIR  (una sola vez; es la parte lenta porque ejecuta el detector sobre cada fotografía)",
            e2="ETAPA 2 · DECIDIR  (segundos; se puede repetir con otros umbrales sin volver a la etapa 1)",
            a=["Fotografías\n(una carpeta\npor especie)", "Detección\nYOLOv8m\n(caja del ave)", "Recorte cuadrado\ndel ave + copia\nde la foto completa", "Medidas\npor fotografía", "Manifiesto\n(una fila\npor fotografía)"],
            med="confianza de detección · área de la caja\nnitidez · brillo sobre el ave\nhuella pHash de la foto y del recorte",
            b=["Filtros de calidad\n(umbrales de la Tabla 1)", "Casi-duplicados\ndentro de cada especie", "Partición 70/15/15\npor grupo de duplicados", "Conjunto curado\n+ causa registrada\nde cada rechazo"],
            r1="rechaza:  sin ave · ave muy pequeña\nborrosa · subexpuesta", r2="rechaza:  duplicada\n(se conserva la más nítida)", r3="ningún grupo queda\nrepartido entre particiones"),
 "en": dict(e1="STAGE 1 · MEASURE  (run once; the slow part, because the detector runs on every photograph)",
            e2="STAGE 2 · DECIDE  (seconds; can be repeated with other thresholds without returning to stage 1)",
            a=["Photographs\n(one folder\nper species)", "Detection\nYOLOv8m\n(bird box)", "Square crop of\nthe bird + copy of\nthe full photo", "Measurements\nper photograph", "Manifest\n(one row per\nphotograph)"],
            med="detection confidence · box area\nsharpness · brightness on the bird\npHash of the photo and of the crop",
            b=["Quality filters\n(thresholds in Table 1)", "Near-duplicates\nwithin each species", "70/15/15 split\nby duplicate group", "Curated set\n+ recorded cause\nof every rejection"],
            r1="rejects:  no bird · bird too small\nblurry · underexposed", r2="rejects:  duplicate\n(the sharpest is kept)", r3="no group is split\nacross partitions"),
}
AZ, GR, TX, RO = "#1f4e79", "#f3f6fa", "#1a1a1a", "#a33a2a"
def caja(ax, x, y, w, h, t, fc=GR, ec=AZ, fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=TX, fontweight="bold" if bold else "normal", linespacing=1.25)
def flecha(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.2, color=AZ, shrinkA=0, shrinkB=0))
for L, t in T.items():
    fig, ax = plt.subplots(figsize=(10, 4.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.9); ax.axis("off")
    ax.text(0.1, 4.68, t["e1"], fontsize=8.8, fontweight="bold", color=AZ)
    w, h, y = 1.62, 0.95, 3.45; xs = [0.1 + i * 2.045 for i in range(5)]
    for i, x in enumerate(xs):
        caja(ax, x, y, w, h, t["a"][i], fc="#ffffff" if i in (0, 4) else GR)
        if i < 4: flecha(ax, x + w + 0.03, y + h / 2, xs[i + 1] - 0.03, y + h / 2)
    ax.text(xs[3] + w / 2, y - 0.14, t["med"], ha="center", va="top", fontsize=7.4, color="#444444", linespacing=1.3)
    ax.text(0.62, 2.14, t["e2"], fontsize=8.8, fontweight="bold", color=AZ)
    w2, y2 = 2.05, 0.95; xs2 = [0.1 + i * 2.583 for i in range(4)]
    xm, xf, yr = xs[4] + w / 2, xs2[0] + w2 / 2, 2.52
    ax.plot([xm, xm, xf], [y - 0.03, yr, yr], color=AZ, lw=1.2, solid_capstyle="round", solid_joinstyle="round")
    ax.plot([xf, xf], [yr, 2.36], color=AZ, lw=1.2); ax.plot([xf, xf], [1.98, y2 + h + 0.2], color=AZ, lw=1.2)
    flecha(ax, xf, y2 + h + 0.2, xf, y2 + h + 0.03)
    for i, x in enumerate(xs2):
        caja(ax, x, y2, w2, h, t["b"][i], fc="#ffffff" if i == 3 else GR, bold=(i == 3))
        if i < 3: flecha(ax, x + w2 + 0.03, y2 + h / 2, xs2[i + 1] - 0.03, y2 + h / 2)
    for x, k, col in [(xs2[0], "r1", RO), (xs2[1], "r2", RO), (xs2[2], "r3", "#444444")]:
        ax.text(x + w2 / 2, y2 - 0.14, t[k], ha="center", va="top", fontsize=7.4, color=col, linespacing=1.3)
    fig.savefig(f"fig0_flujo_{L}.png", dpi=220, bbox_inches="tight", pad_inches=0.08, facecolor="white"); plt.close(fig)
