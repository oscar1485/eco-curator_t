"""Registra la tipografia Inter para las figuras del articulo.

Agrega todos los archivos Inter instalados (estaticos como Inter-Bold.ttf o Inter_18pt-Bold.ttf, o el variable) y
usa la familia que tenga negrita, para que fontweight="bold" no caiga al peso normal.
"""
import os
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm


def usar_inter():
    for f in fm.findSystemFonts():
        b = os.path.basename(f).lower()
        if b.startswith("inter") and b.endswith((".ttf", ".otf")):
            try:
                fm.fontManager.addfont(f)
            except Exception:
                pass
    inter = [e for e in fm.fontManager.ttflist if e.name.lower().startswith("inter")]
    negrita = sorted({e.name for e in inter if e.weight in (700, "bold")})
    fam = "Inter" if "Inter" in negrita else (negrita[0] if negrita else (inter[0].name if inter else None))
    if fam:
        plt.rcParams["font.family"] = fam
    return fam


FAMILIA = usar_inter()
