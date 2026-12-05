#!/usr/bin/env python3
"""Paso 27 (revision R1): prueba de equivalencia del macro-F1 entre condiciones (dos pruebas unilaterales, TOST).

Que una diferencia no sea significativa no demuestra que las condiciones sean equivalentes. Este paso repite el
bootstrap pareado del paso 14 (mismas 2.000 remuestras de las imagenes de prueba, misma semilla y mismo orden, de modo
que los IC del 95 % coinciden con la Tabla S3) y, para cada diferencia de macro-F1 entre dos condiciones, calcula:
  - el IC del 90 % (percentiles 5 y 95), que es el que corresponde a una TOST con alfa = 0,05;
  - el p de la TOST para un margen de equivalencia de +-1 y de +-2 puntos de macro-F1: p = max(P*(d <= -m), P*(d >= m)),
    con la distribucion bootstrap d de la diferencia, ajustado con Holm dentro de cada prueba (18 diferencias).
Se declara equivalencia cuando el p ajustado es < 0,05 (equivale a que el IC del 90 % quede dentro de +-m, con la
correccion por comparaciones multiples). El margen de 1 punto es del orden de la desviacion estandar entre semillas
(0,4-0,9 puntos en MobileNetV3-Large); se fijo despues de ver los resultados y se informa tambien el de 2 puntos.

Salida: resultados/revision/equivalencia_macro_f1.csv
Uso:  python 27_equivalencia.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from comun import AQUI

R = AQUI / "resultados"
OUT = R / "revision"
B = 2000
rng = np.random.default_rng(12345)            # misma semilla y mismo orden de sorteo que el paso 14
ARQ = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
COND = ["A_cruda_completa", "B_recorte", "C_curada", "D_control_aleatorio", "E_filtrada_completa"]
PARES = [("C_curada", "A_cruda_completa"), ("C_curada", "D_control_aleatorio"), ("B_recorte", "A_cruda_completa"),
         ("C_curada", "B_recorte"), ("E_filtrada_completa", "A_cruda_completa"), ("C_curada", "E_filtrada_completa")]
MARGENES = (1.0, 2.0)


def holm(p):
    p = np.asarray(p, float); m = len(p); orden = np.argsort(p); aj = np.empty(m); acc = 0
    for r, i in enumerate(orden):
        acc = max(acc, (m - r) * p[i]); aj[i] = min(1.0, acc)
    return aj


def macro_f1_rapido(y, yp, k):
    f = np.zeros(y.shape[0])
    for c in range(k):
        tp = ((yp == c) & (y == c)).sum(1); fp = ((yp == c) & (y != c)).sum(1); fn = ((yp != c) & (y == c)).sum(1)
        d = 2 * tp + fp + fn
        f += np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)
    return f / k


def semillas_completas(arq):
    por_cond = [{int(p.parent.name.rsplit("__s", 1)[1]) for p in (R / "entrenamientos").glob(f"{c}__{arq}__s*/predicciones_test_limpio.csv")
                 if p.parent.name.rsplit("__s", 1)[1].isdigit()} for c in COND]
    return sorted(set.intersection(*por_cond))


def cargar(ruta):
    d = pd.read_csv(ruta)
    d["clave"] = d["origen"].astype(str).str.split("/").str[-2:].str.join("/")
    return d.sort_values("clave").reset_index(drop=True)


def main():
    filas = []
    for test in ("test_limpio", "test_completo"):
        for arq in ARQ:
            SEM = semillas_completas(arq)
            pred = {(c, s): cargar(R / "entrenamientos" / f"{c}__{arq}__s{s}" / f"predicciones_{test}.csv") for c in COND for s in SEM}
            base = pred[(COND[0], 0)]
            clases = sorted(base["real"].unique()); cid = {c: i for i, c in enumerate(clases)}; k = len(clases)
            y = base["real"].map(cid).to_numpy(); n = len(y)
            idx = rng.integers(0, n, size=(B, n))
            Y = y[idx]
            boot = {c: np.mean([macro_f1_rapido(Y, pred[(c, s)]["predicha"].map(cid).to_numpy()[idx], k) for s in SEM], 0) * 100
                    for c in COND}
            for a, c in PARES:
                d = boot[a] - boot[c]
                obs = (np.mean([f1_score(y, pred[(a, s)]["predicha"].map(cid), average="macro") for s in SEM]) -
                       np.mean([f1_score(y, pred[(c, s)]["predicha"].map(cid), average="macro") for s in SEM])) * 100
                fila = dict(test=test, arq=arq, par=f"{a[0]}-{c[0]}", semillas=len(SEM), dif=obs,
                            ic95_inf=np.percentile(d, 2.5), ic95_sup=np.percentile(d, 97.5),
                            ic90_inf=np.percentile(d, 5), ic90_sup=np.percentile(d, 95))
                for m in MARGENES:
                    fila[f"p_tost_{m:g}"] = max((d <= -m).mean(), (d >= m).mean())
                filas.append(fila)
    T = pd.DataFrame(filas)
    for m in MARGENES:
        col = f"p_tost_{m:g}"
        T[col + "_holm"] = np.nan
        for test, g in T.groupby("test"):
            T.loc[g.index, col + "_holm"] = holm(g[col])
        T[f"equivalente_{m:g}"] = T[col + "_holm"] < 0.05

    # comprobacion contra el paso 14 (Tabla S3)
    ref = pd.read_csv(OUT / "diferencias_ic_bootstrap.csv")
    chk = T.merge(ref, on=["test", "arq", "par"], suffixes=("", "_14"))
    assert len(chk) == len(T)
    err = max((chk.ic95_inf - chk.ic_inf).abs().max(), (chk.ic95_sup - chk.ic_sup).abs().max(), (chk.dif - chk.dif_14).abs().max())
    print(f"Diferencia maxima con el paso 14 (IC 95 % y diferencia): {err:.2e}")
    assert err < 1e-6

    T.to_csv(OUT / "equivalencia_macro_f1.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(T.round(3).to_string())
    for m in MARGENES:
        print(f"Equivalentes con margen +-{m:g}:", T.groupby("test")[f"equivalente_{m:g}"].sum().to_dict())


if __name__ == "__main__":
    main()
