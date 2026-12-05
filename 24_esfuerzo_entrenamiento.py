#!/usr/bin/env python3
"""Paso 24 (revision R1): esfuerzo de entrenamiento con parada temprana y curvas de aprendizaje.

Todas las condiciones tienen 150 pasos de optimizacion por epoca y un maximo de 30 epocas; la parada temprana
(8 epocas sin mejorar el macro-F1 de validacion) hace que el numero total de pasos varie entre corridas. Este paso
lee resultados/entrenamientos/*/historial.csv y metricas.json de las 80 corridas y resume, por arquitectura y
condicion: epocas entrenadas, mejor epoca, pasos hasta la mejor epoca, pasos totales y minutos; cuantas corridas
llegaron al tope de 30 epocas; y si, dentro de cada condicion, las corridas con mas pasos obtuvieron mejor macro-F1
de prueba (correlacion de Spearman sobre los valores centrados por condicion). Tambien dibuja las curvas de
aprendizaje (macro-F1 de validacion y perdida de entrenamiento por epoca, media de las semillas).

Salidas: resultados/revision/esfuerzo_entrenamiento_por_corrida.csv, esfuerzo_entrenamiento.csv,
         esfuerzo_entrenamiento_correlacion.csv y resultados/figuras_en/curvas_aprendizaje.png (y .pdf)
Uso:  python 24_esfuerzo_entrenamiento.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from comun import AQUI

R = AQUI / "resultados"
OUT = R / "revision"
ARQ = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
NOMBRE = {"mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}
COND = ["A_cruda_completa", "B_recorte", "C_curada", "D_control_aleatorio", "E_filtrada_completa"]
ETIQ = {"A_cruda_completa": "A · raw, full photo", "B_recorte": "B · crop only", "C_curada": "C · curated",
        "D_control_aleatorio": "D · random control", "E_filtrada_completa": "E · filtered, full photo"}
# mismos colores que 07_figuras.py: cada condicion conserva su color en todas las figuras
COLOR = {"A_cruda_completa": "#2a78d6", "B_recorte": "#eb6834", "C_curada": "#1baf7a",
         "D_control_aleatorio": "#eda100", "E_filtrada_completa": "#e87ba4"}
TINTA, TENUE, REJILLA = "#1f1f1e", "#6b6a63", "#e6e5e0"
PASOS_EPOCA, EPOCAS_MAX = 150, 30


def main():
    tabla = pd.read_csv(R / "tabla_por_corrida.csv")
    filas, curvas = [], {}
    for carpeta in sorted((R / "entrenamientos").glob("*__*__s*")):
        m = json.loads((carpeta / "metricas.json").read_text(encoding="utf-8"))
        h = pd.read_csv(carpeta / "historial.csv")
        cond, arq, s = m["condicion"], m["modelo"], int(m["seed"])
        assert m["pasos_por_epoca"] == PASOS_EPOCA
        f1 = tabla[(tabla.modelo == arq) & (tabla.condicion == cond) & (tabla.seed == s)].set_index("test").macro_f1
        filas.append(dict(arquitectura=arq, condicion=cond, semilla=s, epocas_entrenadas=int(h.epoca.max()),
                          mejor_epoca=int(m["mejor_epoca"]), pasos_hasta_mejor=int(m["mejor_epoca"]) * PASOS_EPOCA,
                          pasos_totales=int(h.epoca.max()) * PASOS_EPOCA, minutos=float(m["minutos_entrenamiento"]),
                          llego_al_tope=int(h.epoca.max()) >= EPOCAS_MAX,
                          macro_f1_limpio=float(f1["test_limpio"]), macro_f1_completo=float(f1["test_completo"])))
        curvas.setdefault((arq, cond), []).append(h.set_index("epoca")[["val_macro_f1", "loss_train"]])
    P = pd.DataFrame(filas).sort_values(["arquitectura", "condicion", "semilla"])
    assert len(P) == 80, len(P)
    P.to_csv(OUT / "esfuerzo_entrenamiento_por_corrida.csv", index=False)

    agg = {"semilla": "size", "epocas_entrenadas": ["mean", "std", "min", "max"], "mejor_epoca": ["mean", "std", "min", "max"],
           "pasos_hasta_mejor": ["mean", "std"], "pasos_totales": ["mean", "std"], "minutos": ["mean", "std"],
           "llego_al_tope": "sum"}
    S = P.groupby(["arquitectura", "condicion"]).agg(agg)
    S.columns = ["semillas" if a == "semilla" else (f"{a}" if b in ("sum",) else f"{a}_{b}") for a, b in S.columns]
    S = S.reset_index()
    S.to_csv(OUT / "esfuerzo_entrenamiento.csv", index=False, float_format="%.1f")

    # dentro de cada condicion: ¿mas pasos, mejor macro-F1? (valores centrados por arquitectura y condicion)
    cor = []
    for arq in ARQ + ["todas"]:
        Q = P if arq == "todas" else P[P.arquitectura == arq]
        C = Q.copy()
        for col in ("pasos_totales", "pasos_hasta_mejor", "macro_f1_limpio", "macro_f1_completo"):
            C[col] = C[col] - C.groupby(["arquitectura", "condicion"])[col].transform("mean")
        for pasos in ("pasos_hasta_mejor", "pasos_totales"):
            for test in ("macro_f1_limpio", "macro_f1_completo"):
                r, p = spearmanr(C[pasos], C[test])
                cor.append(dict(arquitectura=arq, pasos=pasos, test=test, corridas=len(C), spearman_rho=r, p=p))
    K = pd.DataFrame(cor)
    K.to_csv(OUT / "esfuerzo_entrenamiento_correlacion.csv", index=False, float_format="%.3f")

    # diferencias entre condiciones sin ajustar y ajustadas por los pasos totales (regresion lineal por arquitectura:
    # macro-F1 ~ condicion + pasos_totales; la diferencia ajustada es la de los coeficientes de condicion)
    pares = [("C_curada", "A_cruda_completa"), ("C_curada", "D_control_aleatorio"), ("B_recorte", "A_cruda_completa"),
             ("C_curada", "B_recorte"), ("E_filtrada_completa", "A_cruda_completa"), ("C_curada", "E_filtrada_completa")]
    aj = []
    for arq in ARQ:
        Q = P[P.arquitectura == arq].reset_index(drop=True)
        X = np.column_stack([np.ones(len(Q))] + [(Q.condicion == c).astype(float) for c in COND[1:]] + [Q.pasos_totales / 1000])
        for test in ("macro_f1_limpio", "macro_f1_completo"):
            beta, *_ = np.linalg.lstsq(X, Q[test].to_numpy(), rcond=None)
            efecto = {COND[0]: 0.0, **{c: beta[i + 1] for i, c in enumerate(COND[1:])}}
            medias = Q.groupby("condicion")[test].mean()
            for a, b in pares:
                aj.append(dict(arquitectura=arq, test=test, par=f"{a[0]}-{b[0]}", dif_sin_ajustar=medias[a] - medias[b],
                               dif_ajustada_por_pasos=efecto[a] - efecto[b], pendiente_por_1000_pasos=beta[-1]))
    A = pd.DataFrame(aj)
    A.to_csv(OUT / "esfuerzo_entrenamiento_ajuste.csv", index=False, float_format="%.3f")
    print(A.round(2).to_string())

    # curvas de aprendizaje
    plt.rcParams.update({  # mismo estilo que 07_figuras.py
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": "#b9b8b0", "axes.linewidth": 0.6, "axes.labelcolor": TINTA, "text.color": TINTA,
        "xtick.color": TENUE, "ytick.color": TENUE, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42})
    fig, ejes = plt.subplots(2, 3, figsize=(11, 6.0), sharex=True)
    for j, arq in enumerate(ARQ):
        for c in COND:
            if (arq, c) not in curvas:
                continue
            H = curvas[(arq, c)]
            for i, (col, esc) in enumerate((("val_macro_f1", 100), ("loss_train", 1))):
                M = pd.concat([h[col] for h in H], axis=1) * esc
                media = M.mean(axis=1)
                n = M.notna().sum(axis=1)
                media = media[n >= max(2, len(H) // 2)]   # epocas a las que llego al menos la mitad de las semillas
                ejes[i, j].plot(media.index, media.values, color=COLOR[c], lw=1.6, label=ETIQ[c])
        ejes[0, j].set_title(f"{NOMBRE[arq]} ({len(curvas[(arq, COND[0])])} seeds)", loc="left", fontsize=9.5)
        ejes[0, j].set_ylim(88, 100)          # la primera o las dos primeras epocas quedan por debajo (vease el pie)
        ejes[1, j].set_xlabel("Epoch")
    ejes[0, 0].set_ylabel("Validation macro-F1 (%)")
    ejes[1, 0].set_ylabel("Training loss")
    ejes[0, 2].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(R / "figuras_en" / f"curvas_aprendizaje.{ext}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S.round(1).to_string())
    print(K.round(3).to_string())


if __name__ == "__main__":
    main()
