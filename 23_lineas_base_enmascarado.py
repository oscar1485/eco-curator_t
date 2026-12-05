#!/usr/bin/env python3
"""Paso 23 (revision R1): lineas de base de azar y sensibilidad de la prueba de enmascarado.

Sin reentrenar ni volver a correr los modelos: usa las predicciones por imagen guardadas por el paso 13
(resultados/explicabilidad/control_area_predicciones.csv.gz: original, solo ave y solo fondo de los 80 modelos, con la
vista propia y la de la otra condicion) y las medidas de cada fotografia (resultados/splits.csv).

1. Lineas de base de azar con clases desbalanceadas: uniforme (1/k), adivinar con las frecuencias de las clases
   (suma de p^2) y responder siempre la clase mas frecuente. En la prueba limpia y en las dos pruebas entre fuentes.
2. Sensibilidad del enmascarado a la calidad de la caja: se repite la exactitud con solo el fondo y con solo el ave en
   subconjuntos de la prueba limpia (todas; una sola deteccion; confianza >= 0,7; una sola deteccion y confianza
   >= 0,7; caja entera dentro del recorte central que se evalua en la foto completa). Diferencia A - C con la prueba
   de Welch entre semillas y correccion de Holm en toda la familia.

Salidas (resultados/revision/): lineas_base_azar.csv, enmascarado_sensibilidad.csv, enmascarado_sensibilidad_AC.csv
Uso:  python 23_lineas_base_enmascarado.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from comun import AQUI

R = AQUI / "resultados"
OUT = R / "revision"
ARQ = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
COND = ["A_cruda_completa", "B_recorte", "C_curada", "D_control_aleatorio", "E_filtrada_completa"]
VISTA_PROPIA = {"A_cruda_completa": "completa", "E_filtrada_completa": "completa", "B_recorte": "recorte",
                "C_curada": "recorte", "D_control_aleatorio": "recorte"}


def holm(p):
    p = np.asarray(p, float); m = len(p); orden = np.argsort(p); aj = np.empty(m); acc = 0
    for r, i in enumerate(orden):
        acc = max(acc, (m - r) * p[i]); aj[i] = min(1.0, acc)
    return aj


def lineas_base(clases, nombre, n_clases):
    p = pd.Series(clases).value_counts(normalize=True)
    return dict(prueba=nombre, imagenes=len(clases), clases=n_clases, azar_uniforme_pct=100 / n_clases,
                azar_frecuencias_pct=100 * float((p ** 2).sum()), clase_mayoritaria_pct=100 * float(p.iloc[0]),
                clase_mayoritaria=p.index[0])


def fraccion_en_recorte_central(s):
    """Fraccion del area de la caja que cae dentro del recorte central de 224 px que se evalua en la foto completa
    (lado corto a 256 px y recorte central de 224 px: en coordenadas originales, un cuadrado de lado 224/256 del lado
    corto, centrado)."""
    lado = s[["ancho", "alto"]].min(axis=1) * 224 / 256
    cx, cy = s.ancho / 2, s.alto / 2
    rx1, rx2, ry1, ry2 = cx - lado / 2, cx + lado / 2, cy - lado / 2, cy + lado / 2
    ix = (np.minimum(s.x2, rx2) - np.maximum(s.x1, rx1)).clip(lower=0)
    iy = (np.minimum(s.y2, ry2) - np.maximum(s.y1, ry1)).clip(lower=0)
    area = (s.x2 - s.x1) * (s.y2 - s.y1)
    return ix * iy / area


def main():
    sp = pd.read_csv(R / "splits.csv", low_memory=False)
    limpio = sp[(sp.particion == "test") & (sp.curada == True)].copy()
    assert len(limpio) == 1702, len(limpio)
    assert limpio.archivo.is_unique

    # ------------------------------------------------------------------ 1. lineas de base
    filas = [lineas_base(limpio.clase, "principal: prueba limpia", 19)]
    ref = next((R / "prueba_fuentes").glob("completa__mobilenet_v3_large__s0"))
    for archivo, nombre in [("predicciones_test_misma_fuente__todas.csv", "entre fuentes: misma fuente (Macaulay)"),
                            ("predicciones_test_otra_fuente__todas.csv", "entre fuentes: otra fuente (iNaturalist)")]:
        d = pd.read_csv(ref / archivo)
        filas.append(lineas_base(d.real, nombre, 8))
    base = pd.DataFrame(filas)
    base.to_csv(OUT / "lineas_base_azar.csv", index=False, float_format="%.2f")
    print(base.to_string())

    # ------------------------------------------------------------------ 2. sensibilidad del enmascarado
    limpio["frac_central"] = fraccion_en_recorte_central(limpio)
    subconjuntos = {
        "todas": limpio.archivo,
        "una_deteccion": limpio.archivo[limpio.n_aves == 1],
        "confianza_0.7": limpio.archivo[limpio.conf >= 0.7],
        "una_deteccion_y_confianza_0.7": limpio.archivo[(limpio.n_aves == 1) & (limpio.conf >= 0.7)],
        "caja_entera_en_recorte_central": limpio.archivo[limpio.frac_central >= 0.99],
    }
    for k, v in subconjuntos.items():
        print(f"{k:34s} {len(v):5d} imagenes ({100 * len(v) / len(limpio):.1f} %)")

    pr = pd.read_csv(R / "explicabilidad" / "control_area_predicciones.csv.gz")
    for c in ("original", "solo_ave", "solo_fondo"):
        pr[c + "_ok"] = (pr[c] == pr.real).astype(float)
    pr["propia"] = pr.condicion.map(VISTA_PROPIA) == pr.vista_evaluacion

    filas, dif = [], []
    for sub, archivos in subconjuntos.items():
        g = pr[pr.archivo.isin(set(archivos))]
        clases_sub = limpio.set_index("archivo").loc[list(archivos), "clase"]
        mayor = 100 * clases_sub.value_counts(normalize=True).iloc[0]
        por_semilla = g.groupby(["modelo", "condicion", "vista_evaluacion", "propia", "seed"])[
            ["original_ok", "solo_ave_ok", "solo_fondo_ok"]].mean() * 100
        resumen = por_semilla.groupby(["modelo", "condicion", "vista_evaluacion", "propia"]).agg(["mean", "std"])
        resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
        resumen = resumen.reset_index()
        resumen.insert(0, "subconjunto", sub); resumen["imagenes"] = len(archivos)
        resumen["clase_mayoritaria_pct"] = mayor
        filas.append(resumen)
        for arq in ARQ:
            for vista in ("propia", "completa", "recorte"):
                def valores(cond):
                    x = por_semilla.reset_index()
                    x = x[(x.modelo == arq) & (x.condicion == cond)]
                    x = x[x.propia] if vista == "propia" else x[x.vista_evaluacion == vista]
                    return x.solo_fondo_ok.to_numpy()
                a, c = valores("A_cruda_completa"), valores("C_curada")
                t = ttest_ind(a, c, equal_var=False)
                dif.append(dict(subconjunto=sub, imagenes=len(archivos), arquitectura=arq, vista=vista,
                                A_solo_fondo=a.mean(), C_solo_fondo=c.mean(), dif_A_menos_C=a.mean() - c.mean(),
                                semillas=len(a), p_welch=t.pvalue))
    S = pd.concat(filas, ignore_index=True)
    S.to_csv(OUT / "enmascarado_sensibilidad.csv", index=False, float_format="%.2f")
    D = pd.DataFrame(dif)
    D["p_holm"] = holm(D.p_welch)
    D.to_csv(OUT / "enmascarado_sensibilidad_AC.csv", index=False, float_format="%.4g")

    # comprobacion: con todas las imagenes y la vista propia deben salir las cifras de las Tablas 5 y 8
    chk = S[(S.subconjunto == "todas") & S.propia].pivot(index="condicion", columns="modelo", values="solo_fondo_ok_mean")
    print("\nSolo fondo, vista propia, todas (comparar con Tablas 5 y 8):\n", chk.round(1).to_string())
    pd.set_option("display.width", 220)
    print("\nA - C con solo el fondo:\n", D.round(3).to_string())


if __name__ == "__main__":
    main()
