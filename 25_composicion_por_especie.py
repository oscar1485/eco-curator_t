#!/usr/bin/env python3
"""Paso 25 (revision R1): composicion por especie, desbalance de clases y composicion de los conjuntos.

Lee resultados/splits.csv (una fila por fotografia, con la fuente, la deteccion, la decision del curador, la particion
y la marca del control D) y resultados/prueba_fuentes/seleccion.csv (prueba entre fuentes). Sin reentrenar.

1. Por especie: fotografias, deteccion del ave (con caja >= 0,25) en total y por fuente, aceptacion, proporcion de la
   especie antes y despues de la curacion y en los conjuntos de entrenamiento de A y C.
2. Desbalance antes y despues: razon entre la especie mas y la menos numerosa, coeficiente de variacion y equidad de
   Shannon (H / ln k).
3. Control D frente a C: decision del curador sobre las imagenes de D y numero de grupos de casi duplicados distintos
   (escenas distintas) en entrenamiento y validacion.
4. Prueba entre fuentes: imagenes de cada especie por fuente y uso (entrenamiento, validacion, prueba de la misma
   fuente y prueba de la otra fuente) y modelos entrenados.

Salidas (resultados/revision/): composicion_por_especie.csv, desbalance_clases.csv, composicion_control_D.csv,
        composicion_prueba_fuentes.csv
Uso:  python 25_composicion_por_especie.py
"""
import numpy as np
import pandas as pd

from comun import AQUI, fuente_por_archivo

R = AQUI / "resultados"
OUT = R / "revision"


def desbalance(conteos, nombre):
    n = np.asarray(conteos, float); p = n / n.sum()
    return dict(conjunto=nombre, imagenes=int(n.sum()), especies=len(n), max=int(n.max()), min=int(n.min()),
                razon_max_min=n.max() / n.min(), coef_variacion=n.std(ddof=0) / n.mean(),
                equidad_shannon=float(-(p * np.log(p)).sum() / np.log(len(n))))


def main():
    s = pd.read_csv(R / "splits.csv", low_memory=False)
    if "fuente" not in s.columns:
        s["fuente"] = fuente_por_archivo(s.archivo)
    s["con_caja"] = s.con_ave == True

    # ---------------------------------------------------------------- 1. por especie
    g = s.groupby("clase")
    E = pd.DataFrame({
        "fotografias": g.size(),
        "inaturalist": g.apply(lambda x: (x.fuente == "iNaturalist").sum()),
        "macaulay": g.apply(lambda x: (x.fuente == "Macaulay").sum()),
        "deteccion_pct": g.con_caja.mean() * 100,
        "deteccion_inat_pct": g.apply(lambda x: 100 * x[x.fuente == "iNaturalist"].con_caja.mean() if (x.fuente == "iNaturalist").any() else np.nan),
        "deteccion_macaulay_pct": g.apply(lambda x: 100 * x[x.fuente == "Macaulay"].con_caja.mean() if (x.fuente == "Macaulay").any() else np.nan),
        "aceptadas": g.curada.sum(),
        "aceptacion_pct": g.curada.mean() * 100,
        "duplicados": g.apply(lambda x: (x.causa == "duplicado").sum()),
        "sin_ave": g.apply(lambda x: (x.causa == "sin_ave").sum()),
    })
    E["proporcion_antes_pct"] = 100 * E.fotografias / E.fotografias.sum()
    E["proporcion_despues_pct"] = 100 * E.aceptadas / E.aceptadas.sum()
    E["cambio_proporcion_pts"] = E.proporcion_despues_pct - E.proporcion_antes_pct
    trA = s[s.particion == "train"].clase.value_counts()
    trC = s[(s.particion == "train") & (s.curada == True)].clase.value_counts()
    E["entrenamiento_A"] = trA; E["entrenamiento_C"] = trC
    E = E.sort_values("aceptacion_pct").reset_index()
    E.to_csv(OUT / "composicion_por_especie.csv", index=False, float_format="%.2f")

    # ---------------------------------------------------------------- 2. desbalance
    B = pd.DataFrame([desbalance(E.fotografias, "todas las fotografias (13.353)"),
                      desbalance(E.aceptadas, "curadas (10.717)"),
                      desbalance(E.entrenamiento_A, "entrenamiento A"),
                      desbalance(E.entrenamiento_C, "entrenamiento C"),
                      desbalance(s[(s.particion == "test") & (s.curada == True)].clase.value_counts(), "prueba limpia")])
    B.to_csv(OUT / "desbalance_clases.csv", index=False, float_format="%.3f")

    # ---------------------------------------------------------------- 3. control D frente a C
    filas = []
    for part in ("train", "val"):
        C = s[(s.particion == part) & (s.curada == True)]
        D = s[(s.particion == part) & (s.control_D == True)]
        for nombre, X in (("C curada", C), ("D control aleatorio", D)):
            causas = X.causa.value_counts()
            filas.append({"particion": part, "condicion": nombre, "imagenes": len(X),
                          "grupos_casi_duplicados_distintos": X.grupo_dup.nunique(),
                          **{f"decision_{k}": int(causas.get(k, 0)) for k in ("aceptada", "duplicado", "borrosa", "area_pequena", "oscura")}})
    Dc = pd.DataFrame(filas)
    Dc.to_csv(OUT / "composicion_control_D.csv", index=False)

    # ---------------------------------------------------------------- 4. prueba entre fuentes
    f = pd.read_csv(R / "prueba_fuentes" / "seleccion.csv", low_memory=False)
    f = f[f.uso.notna()]
    Fc = f.pivot_table(index="clase", columns="uso", values="archivo", aggfunc="count", fill_value=0)
    Fc.loc["TOTAL"] = Fc.sum()
    Fc.to_csv(OUT / "composicion_prueba_fuentes.csv")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(E.round(1).to_string()); print(B.round(3).to_string()); print(Dc.to_string()); print(Fc.to_string())
    print("uso x fuente:\n", f.groupby(["uso", "fuente"]).size())


if __name__ == "__main__":
    main()
