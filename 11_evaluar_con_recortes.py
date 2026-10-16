#!/usr/bin/env python3
"""Paso 11: evaluar con RECORTES todos los modelos de la prueba entre fuentes.

Motivo: en el uso previsto el usuario encuadra el ave antes de cargar la imagen. Por eso se evalua
tambien el modelo entrenado con foto completa cuando recibe el recorte del ave (entrada encuadrada),
y se compara con los modelos entrenados con recorte. No reentrena: usa los pesos de 10_prueba_fuentes.py.

Uso:  python 11_evaluar_con_recortes.py
Salidas en resultados/prueba_fuentes/: evaluacion_recortes.log, evaluacion_recortes_por_corrida.csv,
evaluacion_recortes_resumen.csv, y resumen_completo.csv (todas las corridas, todas las semillas, con
la evaluacion propia de cada modelo).
"""
import importlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from comun import cargar_config, ruta_pesos


class Registro:
    def __init__(self, ruta):
        self.archivo = open(ruta, "a", encoding="utf-8")
        self.pantalla = sys.stdout

    def write(self, t):
        self.pantalla.write(t); self.archivo.write(t); self.archivo.flush()

    def flush(self):
        self.pantalla.flush(); self.archivo.flush()


def main():
    import torch
    from torch.utils.data import DataLoader
    ent = importlib.import_module("03_entrenar")
    cfg = cargar_config(None)
    base = Path(cfg["resultados"]) / "prueba_fuentes"
    sys.stdout = Registro(base / "evaluacion_recortes.log")
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    df = pd.read_csv(base / "seleccion.csv", dtype={"phash_global": str, "phash_recorte": str})
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    E = cfg["entrenamiento"]
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = disp.type == "cuda"
    kw = dict(num_workers=E["workers"], pin_memory=amp, persistent_workers=E["workers"] > 0)
    _, tf_v = ent.transformaciones("recorte", E["img"])
    filas, completos = [], []
    for carpeta in sorted(p for p in base.iterdir() if (p / "metricas.json").exists()):
        r = json.loads((carpeta / "metricas.json").read_text(encoding="utf-8"))
        fila = {"modelo": r["modelo"], "condicion": r["condicion"], "seed": r["seed"]}
        for k, v in r["tests"].items():
            fila[k + "__f1"] = 100 * v["macro_f1"]
        completos.append(fila)
        pesos = ruta_pesos(cfg, "modelos_fuentes") / f"{carpeta.name}.pt"
        if not pesos.exists():
            print(f"Sin pesos: {carpeta.name}"); continue
        clases = r["clases"]; cid = {c: i for i, c in enumerate(clases)}
        m = ent.crear_modelo(r["modelo"], len(clases)).to(disp)
        m.load_state_dict(torch.load(pesos, map_location=disp))
        f2 = dict(fila)
        for uso in ("test_misma_fuente", "test_otra_fuente"):
            for sub, filtro in (("todas", None), ("curadas", True)):
                f_te = df[df["uso"] == uso]
                if filtro:
                    f_te = f_te[f_te["curada"]]
                ds = ent.Aves(f_te, "recorte", cfg["data_out"], cid, tf_v)
                y, p, _, _ = ent.predecir(m, DataLoader(ds, batch_size=E["batch"] * 2, **kw), disp, amp)
                f2[f"recortes__{uso}__{sub}__f1"] = 100 * ent.metricas(y, p, len(clases))["macro_f1"]
        print(f"{carpeta.name}: otra fuente con recortes (todas) = {f2['recortes__test_otra_fuente__todas__f1']:.2f}")
        filas.append(f2)
    pd.DataFrame(completos).to_csv(base / "resumen_completo.csv", index=False)
    t = pd.DataFrame(filas)
    t.to_csv(base / "evaluacion_recortes_por_corrida.csv", index=False)
    cols = ["recortes__test_misma_fuente__todas__f1", "recortes__test_otra_fuente__todas__f1",
            "recortes__test_otra_fuente__curadas__f1"]
    agg = t.groupby(["modelo", "condicion"])[cols].agg(["mean", "std"]).round(2)
    agg.to_csv(base / "evaluacion_recortes_resumen.csv")
    pd.set_option("display.width", 220)
    print("\nMacro-F1 (%) evaluando TODOS los modelos con recortes del ave (entrada encuadrada):")
    print(agg.to_string())
    ref = t.groupby(["modelo", "condicion"])[["test_otra_fuente__todas__f1"]].mean().round(2)
    print("\nPara comparar, macro-F1 de otra fuente en la evaluacion propia de cada modelo:")
    print(ref.to_string())


if __name__ == "__main__":
    main()
