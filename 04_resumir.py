#!/usr/bin/env python3
"""Paso 4: junta todos los entrenamientos terminados en una tabla (media y desviacion entre semillas)
y calcula la diferencia de cada condicion frente a la linea base A_cruda_completa.

Salidas: resultados/tabla_resultados.csv, resultados/tabla_por_corrida.csv
Uso:  python 04_resumir.py
"""
import json
from pathlib import Path

import pandas as pd

from comun import TESTS, cargar_config

cfg = cargar_config()
res = Path(cfg["resultados"])
filas = []
for f in sorted((res / "entrenamientos").glob("*/metricas.json")):
    if "__PRUEBA" in f.parent.name:
        continue
    m = json.loads(f.read_text(encoding="utf-8"))
    for t in TESTS:
        r = m["tests"][t]
        filas.append({"modelo": m["modelo"], "condicion": m["condicion"], "seed": m["seed"], "test": t,
                      "n_train": m["n_train"], "n_test": r["n"], "accuracy": 100 * r["accuracy"],
                      "macro_f1": 100 * r["macro_f1"], "balanced_accuracy": 100 * r["balanced_accuracy"]})
if not filas:
    raise SystemExit("Aun no hay entrenamientos terminados en resultados/entrenamientos/")

df = pd.DataFrame(filas)
df.to_csv(res / "tabla_por_corrida.csv", index=False)

g = df.groupby(["modelo", "test", "condicion"])
tabla = g.agg(semillas=("seed", "nunique"), n_train=("n_train", "first"), n_test=("n_test", "first"),
              accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
              macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std")).reset_index()

# Diferencia pareada por semilla frente a la linea base
base = df[df["condicion"] == "A_cruda_completa"].set_index(["modelo", "test", "seed"])["macro_f1"]
d = df.set_index(["modelo", "test", "seed"])
d["delta"] = d["macro_f1"] - base.reindex(d.index)
delta = d.reset_index().groupby(["modelo", "test", "condicion"])["delta"].agg(["mean", "std"]).reset_index()
tabla = tabla.merge(delta.rename(columns={"mean": "delta_f1_vs_A", "std": "delta_f1_sd"}), on=["modelo", "test", "condicion"])
tabla = tabla.round(2)
tabla.to_csv(res / "tabla_resultados.csv", index=False)

pd.set_option("display.width", 220)
print(tabla.to_string(index=False))
print(f"\nGuardado en {res / 'tabla_resultados.csv'}")
