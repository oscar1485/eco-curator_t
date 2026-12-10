"""Flujograma del entrenamiento (con los 113 modelos), esquema del control de área y escenarios de ave cortada,
y flujograma de la prueba entre fuentes actualizado. ES y EN."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

import flujos
from flujos import AZ, GRIS, ROJO, VERDE, caja, flecha

import os
REV = os.environ["ECO_REVISION"].rstrip("/") + "/"


def num(x, es, d=1):
    s = f"{x:,.{d}f}"
    if es:
        return s.replace(",", "X").replace(".", ",").replace("X", ".")
    if abs(x) < 10000:                      # norma MDPI: coma de miles solo con cinco o mas cifras
        s = f"{x:.{d}f}"
    return s.replace("-", "\u2212")         # signo menos, no guion


# --------------------------------------------------------------------------------------------- entrenamiento
def fig_entrenamiento(es, ruta):
    T = dict(
        es=dict(
            p="Partición común (una vez)\npor grupos de casi-duplicados dentro de cada especie,\nobjetivo 70/15/15\nentren. 9.593 · valid. 1.886 · prueba 1.874",
            c="Condición A–E\nqué fotografías y qué vista\n(foto completa o recorte)",
            m="Modelo preentrenado en ImageNet\núltima capa → 19 especies;\nse ajustan todas las capas\ndropout 0,2 (MobileNetV3, EfficientNet)\nstochastic depth 0,1 (ConvNeXt)",
            e="Una época = 150 pasos (igual en todas las condiciones)\nlotes de 64 con aumento: recorte aleatorio (50–100 %),\nvolteo, color ±20 %\nAdamW 3 × 10⁻⁴ · decaimiento de pesos 0,05\ncalentamiento 2 épocas + coseno · suavizado de etiquetas 0,1",
            v="Validación: macro-F1\nsi mejora, se guardan\nlos pesos",
            g="¿mejora?",
            si="sí: se toma la mejor época", no="no",
            s="¿8 épocas sin mejora\no época 30?",
            sigue="no: otra época",
            f="Mejor época",
            ev="Evaluación final con la mejor época\ntest limpio (1.702) · test completo (1.874)\nenmascarado · Grad-CAM · control de área",
            rep="Repeticiones: 113 modelos",
            t1="Experimento principal (19 especies)", t2="Prueba entre fuentes (6 especies, solo Macaulay)",
            filas1=[("MobileNetV3-Large", "5 condiciones × 10 semillas", "50"), ("EfficientNet-B0", "5 × 3", "15"),
                    ("ConvNeXt-Tiny", "5 × 3", "15"), ("Subtotal", "", "80")],
            filas2=[("MobileNetV3-Large", "3 condiciones × 5 semillas", "15"), ("EfficientNet-B0", "3 × 3", "9"),
                    ("ConvNeXt-Tiny", "3 × 3", "9"), ("Subtotal", "", "33")],
            nota="Mismos hiperparámetros en todas las condiciones y arquitecturas, fijados antes de entrenar"),
        en=dict(
            p="Common split (once)\nby near-duplicate groups within each species,\ntarget 70/15/15\ntrain 9593 · val 1886 · test 1874",
            c="Condition A–E\nwhich photographs and which view\n(full photo or crop)",
            m="ImageNet-pretrained model\nlast layer → 19 species;\nall layers fine-tuned\ndropout 0.2 (MobileNetV3, EfficientNet)\nstochastic depth 0.1 (ConvNeXt)",
            e="One epoch = 150 steps (same in every condition)\nbatches of 64 with augmentation: random resized crop\n(50–100%), flip, color ±20%\nAdamW 3 × 10$^{\\mathregular{-4}}$ · weight decay 0.05\n2-epoch warm-up + cosine · label smoothing 0.1",
            v="Validation: macro-F1\nif it improves, the\nweights are saved",
            g="improved?",
            si="yes: best epoch is kept", no="no",
            s="8 epochs without\nimprovement or epoch 30?",
            sigue="no: next epoch",
            f="Best epoch",
            ev="Final evaluation with the best epoch\nclean test (1702) · full test (1874)\nmasking · Grad-CAM · area control",
            rep="Repetitions: 113 models",
            t1="Main experiment (19 species)", t2="Cross-source test (6 species, Macaulay only)",
            filas1=[("MobileNetV3-Large", "5 conditions × 10 seeds", "50"), ("EfficientNet-B0", "5 × 3", "15"),
                    ("ConvNeXt-Tiny", "5 × 3", "15"), ("Subtotal", "", "80")],
            filas2=[("MobileNetV3-Large", "3 conditions × 5 seeds", "15"), ("EfficientNet-B0", "3 × 3", "9"),
                    ("ConvNeXt-Tiny", "3 × 3", "9"), ("Subtotal", "", "33")],
            nota="Same hyperparameters for every condition and architecture, fixed before training"))["es" if es else "en"]
    n_esp = len(flujos.datos_fuentes()["esp"])   # especies de la prueba entre fuentes, segun el paso 10
    T["t2"] = T["t2"].replace("(6 ", f"({n_esp} ", 1)
    fig, ax = plt.subplots(figsize=(12.6, 9.4)); ax.set_xlim(0, 12.6); ax.set_ylim(0, 9.4); ax.axis("off")
    caja(ax, 0.1, 7.7, 4.7, 1.6, T["p"], fs=9.2, fc=GRIS)
    caja(ax, 5.2, 7.7, 2.9, 1.6, T["c"], fs=9.6)
    caja(ax, 8.5, 7.7, 4.0, 1.6, T["m"], fs=8.9)
    flecha(ax, 4.8, 8.5, 5.2, 8.5); flecha(ax, 8.1, 8.5, 8.5, 8.5)
    caja(ax, 0.1, 5.5, 5.5, 1.75, T["e"], fs=9.0, fc=GRIS)
    flecha(ax, 10.5, 7.7, 3.0, 7.25)
    caja(ax, 6.0, 5.75, 2.9, 1.25, T["v"], fs=9.4)
    flecha(ax, 5.6, 6.37, 6.0, 6.37)
    caja(ax, 9.3, 5.75, 3.2, 1.25, T["s"], fs=9.2, ec=VERDE)
    flecha(ax, 8.9, 6.37, 9.3, 6.37)
    flecha(ax, 9.7, 5.75, 2.9, 5.5, color="#6b7d92", rad=-0.18)
    ax.text(6.3, 5.25, T["sigue"], fontsize=8.8, color="#555", ha="center")
    ax.text(11.15, 5.1, T["si"], fontsize=8.8, color=VERDE, ha="right")
    flecha(ax, 11.3, 5.75, 11.3, 4.5)
    caja(ax, 5.6, 3.5, 6.9, 1.0, T["ev"], fs=9.2, ec=VERDE, lw=2.2, fc="#eaf3ea")
    ax.text(0.1, 3.95, T["rep"], fontsize=12, fontweight="bold", color=AZ, va="center")
    for k, (tit, filas) in enumerate(((T["t1"], T["filas1"]), (T["t2"], T["filas2"]))):
        x0 = 0.35 if k == 0 else 6.65
        ax.add_patch(Rectangle((x0 - 0.2, 0.75), 5.9, 2.55, fill=False, ec="#6b7d92", lw=1.1))
        ax.text(x0, 3.0, tit, fontsize=9.4, fontweight="bold", color="#222", va="center")
        for i, (a, b, c) in enumerate(filas):
            yy = 2.5 - 0.45 * i
            neg = "bold" if a == "Subtotal" else "normal"
            ax.text(x0, yy, a, fontsize=9, fontweight=neg, va="center")
            ax.text(x0 + 2.0, yy, b, fontsize=8.8, color="#444", va="center")
            ax.text(x0 + 5.4, yy, c, fontsize=9.4, fontweight=neg, ha="right", va="center")
    ax.text(6.3, 0.45, "80 + 33 = 113", fontsize=11.5, fontweight="bold", ha="center", color=AZ, va="center")
    ax.text(6.3, 0.05, T["nota"], fontsize=9.2, color="#555", style="italic", ha="center", va="center")
    fig.savefig(ruta, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


# --------------------------------------------------------------------------------------------- control de area
def miniatura(ax, x, y, w, h, caja_rel, etiqueta):
    """Foto esquematica (rectangulo) con la caja del ave tapada en gris."""
    ax.add_patch(Rectangle((x, y), w, h, fc="#cfe3c6", ec="#557a46", lw=1.2))
    cx, cy, cw, ch = caja_rel
    ax.add_patch(Rectangle((x + cx * w, y + cy * h), cw * w, ch * h, fc="#7a7166", ec="none"))
    ax.text(x + w / 2, y - 0.12, etiqueta, ha="center", va="top", fontsize=8.6, color="#333")


def fig_control_area(es, ruta):
    ca = pd.read_csv(REV + "control_area_pruebas.csv")
    ca = ca[ca.par == "A-C"]
    esc = pd.read_csv(REV + "escenarios_ave_cortada.csv")
    esc = esc[esc.modelo == "mobilenet_v3_large"]
    ARQ = [("mobilenet_v3_large", "MobileNetV3-Large"), ("efficientnet_b0", "EfficientNet-B0"), ("convnext_tiny", "ConvNeXt-Tiny")]
    T = dict(
        es=dict(ta="(a) Control de área: todos los modelos con la misma vista",
                prob="La caja ocupa el 35,8 % de la foto completa y el 58,5 % del recorte:\nal tapar el ave, al modelo de recorte le queda menos fondo.",
                vc="evaluado con\nfoto completa", vr="evaluado con\nrecorte",
                mA="A · entrenado con\nfoto completa", mC="C · entrenado con\nrecorte curado", dif="A − C",
                acc="exactitud con solo el fondo (%), MobileNetV3-Large, 10 semillas",
                bar="Diferencia A − C (puntos), misma vista", sig="* significativa tras Holm",
                tb="(b) Escenarios de ave cortada por el recorte central (foto completa)",
                esc=["completa\n(≥ 99 %)", "cortada\nlevemente", "cortada\n25–50 %", "más de la\nmitad fuera"],
                orig="original", sf="solo fondo", nimg="imágenes",
                nb="MobileNetV3-Large, 10 semillas; cada modelo con su propia vista. Con más de la mitad fuera, casi no hay ave que tapar."),
        en=dict(ta="(a) Area control: every model with the same view",
                prob="The box covers 35.8% of the full photo and 58.5% of the crop:\nwhen the bird is hidden, the crop model has less background left.",
                vc="evaluated on\nfull photo", vr="evaluated on\ncrop",
                mA="A · trained on\nfull photo", mC="C · trained on\ncurated crop", dif="A − C",
                acc="background-only accuracy (%), MobileNetV3-Large, 10 seeds",
                bar="Difference A − C (points), same view", sig="* significant after Holm",
                tb="(b) Scenarios of a bird cut by the center crop (full photo)",
                esc=["complete\n(≥ 99%)", "slightly\ncut", "25–50%\ncut", "more than\nhalf outside"],
                orig="original", sf="background only", nimg="images",
                nb="MobileNetV3-Large, 10 seeds; each model with its own view. With more than half outside, there is almost no bird to hide."))["es" if es else "en"]
    fig = plt.figure(figsize=(13.0, 10.2))
    ax = fig.add_axes([0, 0.45, 0.62, 0.55]); ax.set_xlim(0, 8); ax.set_ylim(0, 5.6); ax.axis("off")
    ax.text(0.1, 5.4, T["ta"], fontsize=12, fontweight="bold", color=AZ, va="center")
    ax.text(0.1, 4.85, T["prob"], fontsize=9.3, va="center", color="#333")
    # cabeceras con miniaturas
    miniatura(ax, 2.75, 3.25, 1.3, 0.87, (0.32, 0.18, 0.36, 0.64), T["vc"])
    miniatura(ax, 5.15, 3.25, 0.87, 0.87, (0.12, 0.10, 0.76, 0.80), T["vr"])
    m = ca[ca.arq == "mobilenet_v3_large"].set_index("vista_evaluacion")
    filas = [(T["mA"], "media_1"), (T["mC"], "media_2")]
    for i, (et, col) in enumerate(filas):
        y = 2.05 - i * 0.75
        ax.text(0.1, y, et, fontsize=9.3, va="center")
        for j, v in enumerate(("completa", "recorte")):
            x = 2.9 + j * 2.25
            caja(ax, x, y - 0.3, 1.1, 0.6, num(m.loc[v, col], es), fs=11, bold=True, ec=AZ if i == 0 else VERDE)
    y = 0.55
    ax.text(0.1, y, T["dif"], fontsize=10, fontweight="bold", va="center")
    for j, v in enumerate(("completa", "recorte")):
        ax.text(2.9 + j * 2.25 + 0.55, y, num(m.loc[v, "dif"], es) + ("*" if m.loc[v, "p_holm"] < 0.05 else ""),
                fontsize=11.5, fontweight="bold", ha="center", va="center", color=ROJO)
    ax.text(0.1, 0.05, T["acc"], fontsize=8.5, color="#555", style="italic")
    # barras por arquitectura
    bx = fig.add_axes([0.68, 0.53, 0.30, 0.36])
    xs, ws = range(len(ARQ)), 0.36
    for j, (v, color) in enumerate((("completa", AZ), ("recorte", "#8fb3d9"))):
        vals = [ca[(ca.arq == a) & (ca.vista_evaluacion == v)].iloc[0] for a, _ in ARQ]
        bx.bar([x + (j - 0.5) * ws for x in xs], [r.dif for r in vals], width=ws, color=color,
               label=T["vc"].replace("\n", " ") if j == 0 else T["vr"].replace("\n", " "))
        for x, r in zip(xs, vals):
            bx.text(x + (j - 0.5) * ws, r.dif + 0.5, num(r.dif, es) + ("*" if r.p_holm < 0.05 else ""), ha="center", fontsize=8.6)
    bx.set_xticks(list(xs)); bx.set_xticklabels([n for _, n in ARQ], fontsize=8.6)
    bx.set_title(T["bar"], fontsize=9.6, loc="left"); bx.spines[["top", "right"]].set_visible(False)
    bx.legend(fontsize=8, frameon=False); bx.set_ylim(0, 28)
    bx.text(0, -0.2, T["sig"], transform=bx.transAxes, fontsize=8, color="#555")
    # escenarios
    fig.text(0.01, 0.40, T["tb"], fontsize=12, fontweight="bold", color=AZ)
    ORD = ["completa (>= 99 %)", "cortada levemente (75-99 %)", "cortada 25-50 % (50-75 % visible)", "mas de la mitad fuera (< 50 %)"]
    REL = [(0.36, 0.30, 0.28, 0.40), (0.70, 0.30, 0.30, 0.40), (0.82, 0.30, 0.18, 0.40), (0.92, 0.30, 0.08, 0.40)]
    sx = fig.add_axes([0.0, 0.25, 1.0, 0.13]); sx.set_xlim(0, 13); sx.set_ylim(0, 1.6); sx.axis("off")
    for k, (o, rel) in enumerate(zip(ORD, REL)):
        x = 0.9 + k * 3.2
        sx.add_patch(Rectangle((x, 0.35), 1.6, 1.07, fc="#cfe3c6", ec="#557a46"))
        cx, cy, cw, ch = rel
        sx.add_patch(Rectangle((x + cx * 1.6, 0.35 + cy * 1.07), min(cw, 1 - cx) * 1.6, ch * 1.07, fc="#d4a017", ec="none"))
        if cx + cw > 1:
            pass
        sx.add_patch(Rectangle((x + 0.2, 0.35), 1.2, 1.07, fill=False, ec="white", lw=1.6, ls="--"))
        n = int(esc[(esc.escenario == o)].imagenes.iloc[0])
        sx.text(x + 0.8, 0.15, f"{T['esc'][k].replace(chr(10), ' ')} · {num(n, es, 0)} {T['nimg']}", ha="center", va="top", fontsize=8.6)
    gx = fig.add_axes([0.06, 0.05, 0.92, 0.14])
    w = 0.2
    for k, o in enumerate(ORD):
        for j, (cond, col, et, color) in enumerate((("A_cruda_completa", "original_mean", "A " + T["orig"], "#8fb3d9"),
                                                    ("C_curada", "original_mean", "C " + T["orig"], "#9fd0a6"),
                                                    ("A_cruda_completa", "solo_fondo_mean", "A " + T["sf"], AZ),
                                                    ("C_curada", "solo_fondo_mean", "C " + T["sf"], VERDE))):
            v = esc[(esc.escenario == o) & (esc.condicion == cond)][col].iloc[0]
            gx.bar(k + (j - 1.5) * w, v, width=w, color=color, label=et if k == 0 else None)
            gx.text(k + (j - 1.5) * w, v + 1.5, num(v, es, 0), ha="center", fontsize=7.6)
    gx.set_xticks(range(4)); gx.set_xticklabels([e.replace("\n", " ") for e in T["esc"]], fontsize=8.6)
    gx.set_ylim(0, 112); gx.spines[["top", "right"]].set_visible(False); gx.set_ylabel("%", fontsize=9)
    gx.legend(fontsize=8, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    fig.text(0.5, 0.005, T["nb"], ha="center", fontsize=8.6, color="#555", style="italic")
    fig.savefig(ruta, dpi=200, facecolor="white"); plt.close(fig)


# --------------------------------------------------------------------------------------------- fuentes (33 modelos)
def fig_fuentes(es, ruta):
    orig = flujos.fig10.__code__
    viejo_es = "× 3–5 semillas = 33 modelos"
    viejo_en = "× 3–5 seeds = 33 models"
    src = open(flujos.__file__, encoding="utf-8").read()
    src = src.replace("3 condiciones × 3 arquitecturas\\n" + viejo_es,
                      "3 condiciones: MobileNetV3 × 5 semillas = 15\\nEfficientNet-B0 × 3 = 9 · ConvNeXt-Tiny × 3 = 9\\n= 33 modelos")
    src = src.replace("3 conditions × 3 architectures\\n" + viejo_en,
                      "3 conditions: MobileNetV3 × 5 seeds = 15\\nEfficientNet-B0 × 3 = 9 · ConvNeXt-Tiny × 3 = 9\\n= 33 models")
    ns = {"__file__": flujos.__file__, "__name__": "flujos_mod"}
    exec(compile(src.split('if __name__ == "__main__":')[0], "flujos_mod", "exec"), ns)
    ns["fig10"](es, ruta)


if __name__ == "__main__":
    for es in (True, False):
        s = "es" if es else "en"
        fig_entrenamiento(es, f"fig_entrenamiento_{s}.png")
        fig_control_area(es, f"fig_control_area_{s}.png")
        fig_fuentes(es, f"fig_flujo_fuentes_{s}.png")
