"""Paso 20: genera las tablas 10, 11 y 12 del articulo (prueba entre fuentes y escenarios de recorte)
a partir de las salidas por corrida de los pasos 10, 11 y 12. Cada tabla se guarda en espanol y en ingles
en resultados/tablas_articulo/. Los valores son media ± desviacion estandar entre semillas.

Uso:  python 20_tablas_articulo.py
"""
import os
import pandas as pd

RAIZ = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(RAIZ, "resultados", "prueba_fuentes")
SAL = os.path.join(RAIZ, "resultados", "tablas_articulo")
ARQ = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
CON = ["completa", "recorte", "curada"]


def f(x, d, es):
    s = f"{x:.{d}f}".replace("-", "−")
    return s.replace(".", ",") if es else s


def tabla10(es):
    t = pd.read_csv(os.path.join(R, "resumen_por_corrida.csv"))
    cols = ["test_misma_fuente__todas__f1", "test_otra_fuente__todas__f1", "caida_f1__todas", "test_otra_fuente__curadas__f1"]
    g = t.groupby(["modelo", "condicion"])[cols]
    m, s = g.mean(), g.std()
    return [[f"{f(m.loc[(a, c), k], 2, es)} ± {f(s.loc[(a, c), k], 2, es)}" for k in cols] for a in ARQ for c in CON]


def tabla11(es):
    r = pd.read_csv(os.path.join(R, "evaluacion_recortes_por_corrida.csv")).groupby(["modelo", "condicion"])
    rm, rs = r.mean(numeric_only=True), r.std(numeric_only=True)
    cols = [("recortes__test_misma_fuente__todas__f1", a) for a in ARQ] + [("recortes__test_otra_fuente__todas__f1", a) for a in ARQ]
    return [[f"{f(rm.loc[(a, c), k], 1, es)} ± {f(rs.loc[(a, c), k], 1, es)}" for k, a in cols] for c in CON]


def tabla12(es):
    x = pd.read_csv(os.path.join(R, "explicabilidad_fuentes_por_corrida.csv")).groupby(["modelo", "condicion", "test"])
    xm, xs = x.mean(numeric_only=True), x.std(numeric_only=True)
    filas = []
    for a in ARQ:
        for c in CON:
            filas.append([
                f(xm.loc[(a, c, "test_misma_fuente"), "energia_en_caja"], 1, es),
                f(xm.loc[(a, c, "test_otra_fuente"), "energia_en_caja"], 1, es),
                f(xm.loc[(a, c, "test_otra_fuente"), "acc_solo_ave"], 1, es),
                f"{f(xm.loc[(a, c, 'test_otra_fuente'), 'acc_solo_fondo'], 1, es)} ± {f(xs.loc[(a, c, 'test_otra_fuente'), 'acc_solo_fondo'], 1, es)}",
            ])
    return filas


def main():
    os.makedirs(SAL, exist_ok=True)
    cabeceras = {
        10: ["modelo", "condicion", "misma_fuente_F1", "otra_fuente_F1", "caida_F1", "otra_fuente_solo_curadas_F1"],
        11: ["condicion", "misma_fuente_" + "MobileNetV3", "misma_fuente_EfficientNet", "misma_fuente_ConvNeXt",
             "otra_fuente_MobileNetV3", "otra_fuente_EfficientNet", "otra_fuente_ConvNeXt"],
        12: ["modelo", "condicion", "energia_en_caja_misma", "energia_en_caja_otra", "acc_solo_ave_otra", "acc_solo_fondo_otra"],
    }
    for es in (True, False):
        lengua = "es" if es else "en"
        filas10 = tabla10(es)
        filas11 = tabla11(es)
        filas12 = tabla12(es)
        d10 = pd.DataFrame([[a, c] + fila for a in ARQ for c in CON for fila in [filas10[ARQ.index(a) * 3 + CON.index(c)]]],
                           columns=cabeceras[10])
        d11 = pd.DataFrame([[c] + fila for c, fila in zip(CON, filas11)], columns=cabeceras[11])
        d12 = pd.DataFrame([[a, c] + fila for a in ARQ for c in CON for fila in [filas12[ARQ.index(a) * 3 + CON.index(c)]]],
                           columns=cabeceras[12])
        for n, d in ((10, d10), (11, d11), (12, d12)):
            ruta = os.path.join(SAL, f"tabla{n}_{lengua}.csv")
            d.to_csv(ruta, index=False, encoding="utf-8-sig", sep=";")
            print(ruta)


if __name__ == "__main__":
    main()
