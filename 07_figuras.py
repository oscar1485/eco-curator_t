#!/usr/bin/env python3
"""Paso 7: figuras para el articulo (PNG a 300 ppp) en resultados/figuras/ (o figuras_en/).
Solo lee los archivos de resultados; se puede repetir cuantas veces se quiera. Omite lo que aun no exista.

  fig07_curacion_por_especie  (Figura 7) que pasa con las fotos de cada especie en el curador
  fig10_macro_f1              (Figura 10) macro-F1 por condicion en los dos tests (media, desviacion y cada semilla)
  fig11_enmascarado           (Figura 11) accuracy con la imagen original, solo el ave y solo el fondo
  fig13_gradcam_en_caja       (Figura 13) cuanta activacion cae dentro de la caja del ave

El articulo usa las de MobileNetV3-Large (valor por defecto de --modelo). Con --extra tambien escribe tres graficas
de apoyo que no estan en el articulo (curvas de validacion, recall por especie y matrices de confusion), con
prefijo extra_.

Uso:  python 07_figuras.py [--modelo mobilenet_v3_large] [--idioma es|en] [--extra]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from comun import CONDICIONES, cargar_config

# Idioma de los textos de las figuras: --idioma es (por defecto) o --idioma en
IDIOMA = "en" if "--idioma" in sys.argv and sys.argv[sys.argv.index("--idioma") + 1] == "en" else "es"


def T(es, en):
    return en if IDIOMA == "en" else es

# Paleta categorica en orden fijo: cada condicion conserva su color en todas las figuras
COLOR = {"A_cruda_completa": "#2a78d6", "B_recorte": "#eb6834", "C_curada": "#1baf7a",
         "D_control_aleatorio": "#eda100", "E_filtrada_completa": "#e87ba4"}
ETIQUETA = {"A_cruda_completa": T("A · cruda,\nfoto completa", "A · raw,\nfull photo"), "B_recorte": T("B · solo\nrecorte", "B · crop\nonly"),
            "C_curada": T("C · curada", "C · curated"), "D_control_aleatorio": T("D · control\naleatorio", "D · random\ncontrol"),
            "E_filtrada_completa": T("E · filtrada,\nfoto completa", "E · filtered,\nfull photo")}
CORTA = {c: ETIQUETA[c].replace("\n", " ") for c in ETIQUETA}
CAUSAS = [("aceptada", T("Aceptada", "Accepted"), "#2a78d6"), ("duplicado", T("Duplicada", "Duplicate"), "#eb6834"),
          ("sin_ave", T("Sin ave", "No bird"), "#1baf7a"), ("area_pequena", T("Ave muy pequeña", "Bird too small"), "#eda100"),
          ("borrosa", T("Borrosa", "Out of focus"), "#e87ba4"), ("oscura", T("Subexpuesta", "Underexposed"), "#008300")]
AZUL = LinearSegmentedColormap.from_list("azul", ["#f4f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
TINTA, TENUE, REJILLA = "#1f1f1e", "#6b6a63", "#e6e5e0"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": "#b9b8b0", "axes.linewidth": 0.6, "axes.labelcolor": TINTA, "text.color": TINTA,
    "xtick.color": TENUE, "ytick.color": TENUE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def guardar(fig, carpeta, nombre):
    fig.savefig(carpeta / f"{nombre}.png", dpi=300)
    plt.close(fig)
    print(f"  {nombre}")


def especie(c):
    p = c.title().split()
    return f"{p[0][0]}. {p[1].lower()}" if len(p) > 1 else c.title()


def puntos_por_condicion(ax, d, columna, conds):
    """Un punto tenue por semilla, y encima la media con su desviacion estandar."""
    for i, c in enumerate(conds):
        v = d.loc[d["condicion"] == c, columna].to_numpy()
        if len(v) == 0:
            continue
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color=COLOR[c], alpha=0.35, linewidths=0)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", color=COLOR[c], markersize=6.5,
                    markeredgecolor="white", markeredgewidth=1.2, elinewidth=1.4, capsize=3)
        ax.annotate(f"{v.mean():.1f}", (i, v.mean()), xytext=(11, 0), textcoords="offset points", va="center",
                    fontsize=8, color=TINTA)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([ETIQUETA[c] for c in conds])
    ax.set_xlim(-0.6, len(conds) - 0.3)
    ax.grid(axis="x", visible=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="mobilenet_v3_large")
    ap.add_argument("--config", default=None)
    ap.add_argument("--idioma", default="es", choices=["es", "en"])
    ap.add_argument("--extra", action="store_true", help="tambien las graficas de apoyo que no estan en el articulo")
    args = ap.parse_args()
    NOMBRE_ARQ = {"mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0",
                  "convnext_tiny": "ConvNeXt-Tiny"}.get(args.modelo, args.modelo)
    cfg = cargar_config(args.config)
    res = Path(cfg["resultados"])
    out = res / T("figuras", "figuras_en")
    out.mkdir(parents=True, exist_ok=True)
    conds = list(CONDICIONES)
    print(f"Figuras en {out}")

    # ------------------------------------------------------------------ fig1: curacion por especie
    f = res / "resumen_filtros.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[d["clase"] != "TOTAL"].sort_values("tasa_aceptacion_%")
        fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(d) + 1.1))
        izq = np.zeros(len(d))
        for col, nombre, color in CAUSAS:
            v = 100 * d[col].to_numpy() / d["legibles"].to_numpy()
            ax.barh(range(len(d)), v, left=izq, color=color, edgecolor="white", linewidth=1.0, height=0.72, label=nombre)
            izq += v
        for i, (t, n) in enumerate(zip(d["tasa_aceptacion_%"], d["legibles"])):
            ax.text(101, i, T(f"{t:.0f} %  (n = {n:,})".replace(",", "."), f"{t:.0f}%  (n = {n:,})" if n >= 10000 else f"{t:.0f}%  (n = {n})"), va="center", fontsize=7.5, color=TENUE)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([especie(c) for c in d["clase"]], style="italic", color=TINTA)
        ax.set_xlim(0, 100)
        ax.set_xlabel(T("Porcentaje de las fotos de la especie", "Percentage of the photos of the species"))
        ax.grid(axis="y", visible=False)
        ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5, handlelength=1, columnspacing=1.2)
        guardar(fig, out, "fig07_curacion_por_especie")

    # ------------------------------------------------------------------ fig2: macro-F1 por condicion
    f = res / "tabla_por_corrida.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[d["modelo"] == args.modelo]
        if len(d):
            fig, ejes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
            for ax, (t, titulo) in zip(ejes, [("test_limpio", T("Test limpio (solo imágenes curadas)", "Clean test (curated images only)")),
                                              ("test_completo", T("Test completo (todas las imágenes)", "Full test (all images)"))]):
                puntos_por_condicion(ax, d[d["test"] == t], "macro_f1", conds)
                ax.set_title(titulo, loc="left")
            ejes[1].tick_params(labelleft=True)      # escala visible en los dos paneles (revision R1)
            ejes[0].set_ylabel("Macro-F1 (%)")
            fig.suptitle(T(f"{NOMBRE_ARQ} · media ± desviación estándar entre semillas (puntos tenues = cada semilla)", f"{NOMBRE_ARQ} · mean ± standard deviation across seeds (faint dots = individual seeds)"),
                         fontsize=8.5, color=TENUE, x=0.01, ha="left")
            fig.tight_layout()
            guardar(fig, out, f"fig10_macro_f1_{args.modelo}")

    # ------------------------------------------------------------------ metricas.json de cada corrida
    corridas = []
    for g in sorted((res / "entrenamientos").glob(f"*__{args.modelo}__s*/metricas.json")):
        if "__PRUEBA" not in g.parent.name:
            corridas.append((g.parent, json.loads(g.read_text(encoding="utf-8"))))

    # ------------------------------------------------------------------ fig3: curvas de validacion
    curvas = {}
    for carpeta, m in corridas:
        h = carpeta / "historial.csv"
        if h.exists():
            curvas.setdefault(m["condicion"], []).append(pd.read_csv(h).set_index("epoca")["val_macro_f1"] * 100)
    if args.extra and curvas:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        for c in conds:
            if c in curvas:
                media = pd.concat(curvas[c], axis=1).mean(axis=1)
                ax.plot(media.index, media.values, color=COLOR[c], linewidth=1.8, label=CORTA[c])
        ax.set_xlabel(T("Época", "Epoch"))
        ax.set_ylabel(T("Macro-F1 de validación (%)", "Validation macro-F1 (%)"))
        ax.legend(fontsize=7.5, loc="lower right")
        ax.set_title(T(f"{NOMBRE_ARQ} · media entre semillas (cada condición se valida sobre sus propios datos)", f"{NOMBRE_ARQ} · mean across seeds (each condition is validated on its own data)"),
                     loc="left", fontsize=8.5, color=TENUE)
        guardar(fig, out, f"extra_curvas_validacion_{args.modelo}")

    # ------------------------------------------------------------------ fig4: recall por especie
    if args.extra and corridas:
        clases = corridas[0][1]["clases"]
        for t in ("test_completo", "test_limpio"):
            tabla = pd.DataFrame(index=clases, columns=[c for c in conds if any(m["condicion"] == c for _, m in corridas)], dtype=float)
            for c in tabla.columns:
                cm = sum(np.array(m["tests"][t]["matriz_confusion"]) for _, m in corridas if m["condicion"] == c)
                tabla[c] = 100 * np.diag(cm) / np.maximum(cm.sum(1), 1)
            tabla = tabla.sort_values(tabla.columns[0])
            fig, ax = plt.subplots(figsize=(1.25 * len(tabla.columns) + 2.2, 0.27 * len(tabla) + 1.0))
            vmin = min(60.0, float(np.floor(tabla.values.min() / 10) * 10))
            im = ax.imshow(tabla.values, cmap=AZUL, vmin=vmin, vmax=100, aspect="auto")
            for i in range(tabla.shape[0]):
                for j in range(tabla.shape[1]):
                    v = tabla.values[i, j]
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if v > vmin + 0.62 * (100 - vmin) else TINTA)
            ax.set_xticks(range(tabla.shape[1]))
            ax.set_xticklabels([ETIQUETA[c] for c in tabla.columns])
            ax.set_yticks(range(tabla.shape[0]))
            ax.set_yticklabels([especie(c) for c in tabla.index], style="italic", color=TINTA)
            ax.xaxis.tick_top()
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label=T("Recall (%), semillas agregadas", "Recall (%), seeds pooled"))
            guardar(fig, out, f"extra_recall_por_especie_{t}_{args.modelo}")

        # -------------------------------------------------------------- fig5: confusion A frente a C
        par = [c for c in ("A_cruda_completa", "C_curada") if any(m["condicion"] == c for _, m in corridas)]
        if par:
            fig, ejes = plt.subplots(1, len(par), figsize=(5.4 * len(par), 5.3), squeeze=False)
            for ax, c in zip(ejes[0], par):
                cm = sum(np.array(m["tests"]["test_completo"]["matriz_confusion"]) for _, m in corridas if m["condicion"] == c)
                norm = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
                im = ax.imshow(norm, cmap=AZUL, vmin=0, vmax=100)
                ax.set_xticks(range(len(clases)))
                ax.set_yticks(range(len(clases)))
                ax.set_xticklabels([especie(x) for x in clases], rotation=90, style="italic", fontsize=6.5)
                ax.set_yticklabels([especie(x) for x in clases], style="italic", fontsize=6.5)
                ax.set_xlabel(T("Predicha", "Predicted"))
                ax.set_ylabel(T("Real", "True"))
                ax.grid(False)
                ax.set_title(CORTA[c] + T(" · test completo", " · full test"), loc="left")
            fig.colorbar(im, ax=ejes[0].tolist(), fraction=0.025, pad=0.02, label=T("% de las imágenes de la especie real", "% of the images of the true species"))
            guardar(fig, out, f"extra_confusion_{args.modelo}")

    # ------------------------------------------------------------------ fig6: enmascarado
    f = res / "explicabilidad" / f"enmascarado_por_corrida_{args.modelo}.csv"
    if f.exists():
        d = pd.read_csv(f)
        variantes = [("original", T("Imagen\noriginal", "Original\nimage")), ("solo_ave", T("Solo el ave\n(fondo borrado)", "Bird only\n(background erased)")),
                     ("solo_fondo", T("Solo el fondo\n(ave borrada)", "Background only\n(bird erased)"))]
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for c in conds:
            g = d[d["condicion"] == c].groupby("variante")["accuracy"].agg(["mean", "std"])
            if g.empty:
                continue
            y = [g.loc[v, "mean"] for v, _ in variantes]
            e = [0 if np.isnan(g.loc[v, "std"]) else g.loc[v, "std"] for v, _ in variantes]
            ax.errorbar(range(3), y, yerr=e, color=COLOR[c], marker="o", markersize=6, markeredgecolor="white",
                        markeredgewidth=1.1, linewidth=1.8, capsize=2.5, label=CORTA[c])
        if corridas:
            azar = 100 / len(corridas[0][1]["clases"])
            ax.axhline(azar, color=TENUE, linewidth=0.9, linestyle=(0, (4, 3)))
            ax.text(2.28, azar + 1.2, T(f"azar ({azar:.0f} %)", f"chance ({azar:.0f}%)"), va="bottom", fontsize=7.5, color=TENUE)
        ax.set_xticks(range(3))
        ax.set_xticklabels([n for _, n in variantes])
        ax.set_xlim(-0.3, 2.75)
        ax.set_ylim(0, 102)
        ax.set_ylabel("Accuracy (%)")
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.set_title(T(f"{NOMBRE_ARQ} · ¿qué parte de la imagen sostiene la predicción?", f"{NOMBRE_ARQ} · which part of the image supports the prediction?"), loc="left", fontsize=8.5, color=TENUE)
        guardar(fig, out, f"fig11_enmascarado_{args.modelo}")

    # ------------------------------------------------------------------ fig7: energia de Grad-CAM dentro de la caja
    f = res / "explicabilidad" / f"gradcam_por_corrida_{args.modelo}.csv"
    if f.exists():
        d = pd.read_csv(f)
        cs = [c for c in conds if c in set(d["condicion"])]
        fig, ax = plt.subplots(figsize=(6.4, 3.5))
        puntos_por_condicion(ax, d, "energia_en_caja", cs)
        for i, c in enumerate(cs):                       # referencia: lo que daria una atencion repartida al azar
            a_ = d.loc[d["condicion"] == c, "area_caja"].mean()
            ax.plot([i - 0.28, i + 0.28], [a_, a_], color=TENUE, linewidth=1.0, linestyle=(0, (4, 3)))
            ax.text(i, a_ - 2.5, T(f"caja: {a_:.0f} %", f"box: {a_:.0f}%"), ha="center", va="top", fontsize=7, color=TENUE)
        ax.set_ylim(0, 100)
        ax.set_ylabel(T("Activación de Grad-CAM\ndentro de la caja del ave (%)", "Grad-CAM activation\ninside the bird box (%)"))
        ax.set_title(T(f"{NOMBRE_ARQ} · línea punteada = parte de la imagen que ocupa la caja", f"{NOMBRE_ARQ} · dashed line = share of the image covered by the box"),
                     loc="left", fontsize=8.5, color=TENUE)
        guardar(fig, out, f"fig13_gradcam_en_caja_{args.modelo}")


if __name__ == "__main__":
    main()
