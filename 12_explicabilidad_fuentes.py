#!/usr/bin/env python3
"""Paso 12: explicabilidad en la prueba entre fuentes. ¿Mira el ave tambien en fotos de OTRA fuente?

Usa los pesos de 10_prueba_fuentes.py (no reentrena) y las mismas medidas de 06_explicabilidad.py:
  - Grad-CAM: energia_en_caja (% de la activacion dentro de la caja del ave), area_caja y concentracion
  - Enmascarado: original / solo_ave / solo_fondo (accuracy)
Se calcula sobre test_misma_fuente (Macaulay) y test_otra_fuente (iNaturalist), cada modelo con la
entrada con la que fue entrenado (foto completa o recorte).

Uso:  python 12_explicabilidad_fuentes.py
Salidas en resultados/prueba_fuentes/: explicabilidad_fuentes.log, explicabilidad_fuentes_por_corrida.csv,
explicabilidad_fuentes_resumen.csv
"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from comun import cargar_config, ruta_pesos

ent = importlib.import_module("03_entrenar")
exp = importlib.import_module("06_explicabilidad")
CONDS = {"completa": "completa", "recorte": "recorte", "curada": "recorte"}


class Registro:
    def __init__(self, ruta):
        self.archivo = open(ruta, "a", encoding="utf-8")
        self.pantalla = sys.stdout

    def write(self, t):
        self.pantalla.write(t); self.archivo.write(t); self.archivo.flush()

    def flush(self):
        self.pantalla.flush(); self.archivo.flush()


def main():
    cfg = cargar_config(None)
    E = cfg["entrenamiento"]; n = E["img"]
    base = Path(cfg["resultados"]) / "prueba_fuentes"
    sys.stdout = Registro(base / "explicabilidad_fuentes.log")
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    df = pd.read_csv(base / "seleccion.csv", dtype={"phash_global": str, "phash_recorte": str})
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    filas = []
    for carpeta in sorted(p for p in base.iterdir() if (p / "metricas.json").exists()):
        r = json.loads((carpeta / "metricas.json").read_text(encoding="utf-8"))
        pesos = ruta_pesos(cfg, "modelos_fuentes") / f"{carpeta.name}.pt"
        if not pesos.exists():
            print(f"Sin pesos: {carpeta.name}"); continue
        clases = r["clases"]; ids = {c: i for i, c in enumerate(clases)}
        vista = CONDS[r["condicion"]]
        _, tf = ent.transformaciones(vista, n)
        m = ent.crear_modelo(r["modelo"], len(clases))
        m.load_state_dict(torch.load(pesos, map_location="cpu"))
        m.to(disp).eval()
        capa = exp.capa_objetivo(m, r["modelo"])
        for uso in ("test_misma_fuente", "test_otra_fuente"):
            prueba = df[df["uso"] == uso].reset_index(drop=True)
            carg = DataLoader(exp.AvesConCaja(prueba, vista, cfg["data_out"], ids, tf, n),
                              batch_size=E["batch"], num_workers=E["workers"])
            ys, pr, energia, area = [], {v: [] for v in exp.VARIANTES}, [], []
            for x, y, cajas, _ in carg:
                x, y = x.to(disp), y.to(disp)
                mk = exp.mascara_caja(cajas, n, disp)
                cam, logits = exp.gradcam(m, capa, x, y)
                with torch.no_grad():
                    pa, pf = m(x * mk).argmax(1), m(x * (1 - mk)).argmax(1)
                ys += y.tolist()
                pr["original"] += logits.argmax(1).tolist(); pr["solo_ave"] += pa.tolist(); pr["solo_fondo"] += pf.tolist()
                tot = cam.flatten(1).sum(1)
                dentro = (cam * mk[:, 0]).flatten(1).sum(1)
                energia += torch.where(tot > 0, dentro / tot.clamp(min=1e-12), torch.full_like(tot, float("nan"))).tolist()
                area += mk.flatten(1).mean(1).tolist()
            ys = np.array(ys); energia, area = np.array(energia), np.array(area)
            ok = ~np.isnan(energia) & (area > 0)
            fila = {"modelo": r["modelo"], "condicion": r["condicion"], "seed": r["seed"], "test": uso, "n": len(ys),
                    "energia_en_caja": 100 * energia[ok].mean(), "area_caja": 100 * area[ok].mean(),
                    "concentracion": float((energia[ok] / area[ok]).mean())}
            for v in exp.VARIANTES:
                fila[f"acc_{v}"] = 100 * float((np.array(pr[v]) == ys).mean())
            filas.append(fila)
            print(f"{carpeta.name:40s} {uso:18s} energia en caja {fila['energia_en_caja']:5.1f} % "
                  f"(caja {fila['area_caja']:4.1f} %) | solo fondo {fila['acc_solo_fondo']:5.1f} | solo ave {fila['acc_solo_ave']:5.1f}", flush=True)
        del m
    t = pd.DataFrame(filas)
    t.to_csv(base / "explicabilidad_fuentes_por_corrida.csv", index=False)
    cols = ["energia_en_caja", "area_caja", "concentracion", "acc_original", "acc_solo_ave", "acc_solo_fondo"]
    agg = t.groupby(["modelo", "condicion", "test"])[cols].agg(["mean", "std"]).round(2)
    agg.to_csv(base / "explicabilidad_fuentes_resumen.csv")
    pd.set_option("display.width", 250)
    print("\nExplicabilidad por modelo, condicion y fuente de prueba (media y desviacion entre semillas):")
    print(agg.to_string())
    g = t.groupby(["condicion", "test"])[cols].mean().round(2)
    print("\nPromedio de las tres arquitecturas:")
    print(g.to_string())


if __name__ == "__main__":
    main()
