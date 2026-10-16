#!/usr/bin/env python3
"""Paso 16: compara las cifras de una replica con las publicadas en el articulo.

Lee los resultados publicados (resultados/ de este repositorio) y los de la replica (la carpeta "resultados" de
config.json; por defecto replica/resultados) y escribe en la replica:
  comparacion_con_articulo.csv          macro-F1 y exactitud por arquitectura, condicion y conjunto de prueba
  comparacion_filtros.csv               fotos descartadas por cada causa y aceptadas
  comparacion_fuentes.csv               prueba entre fuentes (macro-F1 en la misma fuente y en la otra)
Una diferencia pequena es esperable: 3.102 de las 13.353 fotografias de datos/imagenes.csv reemplazan a fotografias
del estudio, el numero de semillas puede ser distinto y el entrenamiento en GPU no es determinista bit a bit.
Lo que importa es si se mantienen las conclusiones: el orden de las condiciones y el signo de las diferencias con A.
Uso:  python 16_comparar_con_articulo.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from comun import AQUI, cargar_config

PUB = AQUI / "resultados"


def leer(p):
    return pd.read_csv(p) if p.exists() else None


def main():
    rep = Path(cargar_config()["resultados"])
    if rep.resolve() == PUB.resolve():
        raise SystemExit("La configuracion apunta a los resultados publicados; no hay replica que comparar.")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)

    # 1. filtros
    a, b = leer(PUB / "resumen_filtros.csv"), leer(rep / "resumen_filtros.csv")
    if a is not None and b is not None:
        cols = ["legibles", "sin_ave", "area_pequena", "borrosa", "oscura", "duplicado", "aceptada", "tasa_aceptacion_%"]
        f = pd.DataFrame({"articulo": a.set_index("clase").loc["TOTAL", cols], "replica": b.set_index("clase").loc["TOTAL", cols]})
        f["diferencia"] = f.replica - f.articulo
        f.to_csv(rep / "comparacion_filtros.csv", encoding="utf-8")
        print("== Curacion (total de las 19 especies)\n" + f.to_string() + "\n")

    # 2. experimento principal
    a, b = leer(PUB / "tabla_resultados.csv"), leer(rep / "tabla_resultados.csv")
    if a is None or b is None:
        raise SystemExit(f"Falta tabla_resultados.csv en {PUB if a is None else rep} (ejecute 04_resumir.py).")
    k = ["modelo", "test", "condicion"]
    m = a.merge(b, on=k, how="outer", suffixes=("_articulo", "_replica"))
    m["dif_macro_f1"] = m.macro_f1_replica - m.macro_f1_articulo
    m["dif_accuracy"] = m.accuracy_replica - m.accuracy_articulo
    m["mismo_signo_delta_vs_A"] = np.where(m.condicion == "A_cruda_completa", "",
                                           np.sign(m.delta_f1_vs_A_articulo.round(2)) == np.sign(m.delta_f1_vs_A_replica.round(2)))
    col = k + ["semillas_articulo", "semillas_replica", "macro_f1_articulo", "macro_f1_replica", "dif_macro_f1",
               "delta_f1_vs_A_articulo", "delta_f1_vs_A_replica", "mismo_signo_delta_vs_A", "accuracy_articulo",
               "accuracy_replica", "dif_accuracy"]
    m = m[col].sort_values(k)
    m.to_csv(rep / "comparacion_con_articulo.csv", index=False, encoding="utf-8")
    print("== Experimento principal: macro-F1 (%) media entre semillas")
    print(m[k + ["semillas_articulo", "semillas_replica", "macro_f1_articulo", "macro_f1_replica", "dif_macro_f1",
                 "delta_f1_vs_A_articulo", "delta_f1_vs_A_replica"]].round(2).to_string(index=False))
    for t, g in m.groupby(["modelo", "test"]):
        o_a = list(g.sort_values("macro_f1_articulo", ascending=False).condicion.str[0])
        o_r = list(g.sort_values("macro_f1_replica", ascending=False).condicion.str[0])
        print(f"   orden de condiciones {t[0]:<20} {t[1]:<14} articulo {''.join(o_a)}  replica {''.join(o_r)}")
    print(f"\nDiferencia media absoluta de macro-F1: {m.dif_macro_f1.abs().mean():.2f} puntos "
          f"(maxima {m.dif_macro_f1.abs().max():.2f})")

    # 3. prueba entre fuentes
    a, b = leer(PUB / "prueba_fuentes" / "resumen_completo.csv"), leer(rep / "prueba_fuentes" / "resumen_completo.csv")
    if a is not None and b is not None:
        v = ["test_misma_fuente__todas__f1", "test_otra_fuente__todas__f1"]
        ga = a.groupby(["modelo", "condicion"])[v].mean()
        gb = b.groupby(["modelo", "condicion"])[v].mean()
        c = ga.join(gb, lsuffix="__articulo", rsuffix="__replica", how="outer").round(2)
        c.to_csv(rep / "comparacion_fuentes.csv", encoding="utf-8")
        print("\n== Prueba entre fuentes: macro-F1 (%) media entre semillas\n" + c.to_string())
    print(f"\nTablas en {rep}")


if __name__ == "__main__":
    main()
