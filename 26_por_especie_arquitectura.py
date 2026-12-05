#!/usr/bin/env python3
"""Paso 26 (revision R1): resultados por especie, arquitectura y condicion en la prueba limpia.

Para cada especie (19), arquitectura (3) y condicion (5): imagenes de prueba, exactitud y F1 (prediccion con la imagen
original; media de las semillas), y exactitud con solo el ave y con solo el fondo (prueba de enmascarado con la vista
propia de cada condicion; media de las semillas). Lee las predicciones guardadas (resultados/entrenamientos/*/
predicciones_test_limpio.csv y resultados/explicabilidad/control_area_predicciones.csv.gz); no reentrena.

Salidas (resultados/revision/): por_especie_arquitectura.csv (formato largo) y por_especie_arquitectura_AC.csv
        (formato ancho con las condiciones A y C, la diferencia de solo fondo A - C y el numero de imagenes)
Uso:  python 26_por_especie_arquitectura.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from comun import AQUI

R = AQUI / "resultados"
OUT = R / "revision"
ARQ = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
COND = ["A_cruda_completa", "B_recorte", "C_curada", "D_control_aleatorio", "E_filtrada_completa"]
SEM = {"mobilenet_v3_large": range(10), "efficientnet_b0": range(3), "convnext_tiny": range(3)}
VISTA_PROPIA = {"A_cruda_completa": "completa", "E_filtrada_completa": "completa", "B_recorte": "recorte",
                "C_curada": "recorte", "D_control_aleatorio": "recorte"}


def main():
    filas = []
    for arq in ARQ:
        for cond in COND:
            acc, f1 = [], []
            for s in SEM[arq]:
                d = pd.read_csv(R / "entrenamientos" / f"{cond}__{arq}__s{s}" / "predicciones_test_limpio.csv")
                clases = sorted(set(d.real))
                f1.append(pd.Series(f1_score(d.real, d.predicha, labels=clases, average=None, zero_division=0) * 100, index=clases))
                acc.append(d.assign(ok=d.real == d.predicha).groupby("real").ok.mean() * 100)
                n = d.real.value_counts()
            f1m, accm = pd.concat(f1, axis=1).mean(axis=1), pd.concat(acc, axis=1).mean(axis=1)
            for c in clases:
                filas.append(dict(arquitectura=arq, condicion=cond, clase=c, imagenes=int(n[c]),
                                  exactitud=accm[c], f1=f1m[c], semillas=len(f1)))
    T = pd.DataFrame(filas)

    pr = pd.read_csv(R / "explicabilidad" / "control_area_predicciones.csv.gz")
    pr = pr[pr.condicion.map(VISTA_PROPIA) == pr.vista_evaluacion]
    sp = pd.read_csv(R / "splits.csv", usecols=["archivo", "clase", "particion", "curada"], low_memory=False)
    sp = sp[(sp.particion == "test") & (sp.curada == True)].set_index("archivo").clase
    pr["clase"] = pr.archivo.map(sp)
    assert pr.clase.notna().all()
    for c in ("solo_ave", "solo_fondo"):
        pr[c + "_ok"] = (pr[c] == pr.real) * 100.0
    M = (pr.groupby(["modelo", "condicion", "clase", "seed"])[["solo_ave_ok", "solo_fondo_ok"]].mean()
           .groupby(["modelo", "condicion", "clase"]).mean().reset_index()
           .rename(columns={"modelo": "arquitectura", "solo_ave_ok": "solo_ave", "solo_fondo_ok": "solo_fondo"}))
    T = T.merge(M, on=["arquitectura", "condicion", "clase"], how="left")
    assert T.solo_fondo.notna().all()
    T.to_csv(OUT / "por_especie_arquitectura.csv", index=False, float_format="%.1f")

    W = T[T.condicion.isin(["A_cruda_completa", "C_curada"])].pivot_table(
        index=["clase", "imagenes"], columns=["arquitectura", "condicion"], values=["f1", "solo_fondo"])
    filas = []
    for (clase, n), r in W.iterrows():
        fila = dict(clase=clase, imagenes=n)
        for arq in ARQ:
            fila[f"{arq}_F1_A"] = r[("f1", arq, "A_cruda_completa")]
            fila[f"{arq}_F1_C"] = r[("f1", arq, "C_curada")]
            fila[f"{arq}_fondo_A"] = r[("solo_fondo", arq, "A_cruda_completa")]
            fila[f"{arq}_fondo_C"] = r[("solo_fondo", arq, "C_curada")]
            fila[f"{arq}_fondo_A_menos_C"] = fila[f"{arq}_fondo_A"] - fila[f"{arq}_fondo_C"]
        filas.append(fila)
    A = pd.DataFrame(filas).sort_values("mobilenet_v3_large_fondo_A_menos_C", ascending=False)
    A.to_csv(OUT / "por_especie_arquitectura_AC.csv", index=False, float_format="%.1f")

    # en cuantas especies el modelo A depende mas del fondo que el C, en las tres arquitecturas
    for arq in ARQ:
        d = A[f"{arq}_fondo_A_menos_C"]
        print(f"{arq}: A > C con solo fondo en {int((d > 0).sum())} de {len(d)} especies; mediana {d.median():.1f} puntos")
    todas = (A[[f"{a}_fondo_A_menos_C" for a in ARQ]] > 0).all(axis=1)
    print("A > C en las tres arquitecturas:", int(todas.sum()), "de", len(A))
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(A.round(0).to_string())


if __name__ == "__main__":
    main()
