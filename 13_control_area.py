#!/usr/bin/env python3
"""Paso 13 (revision): control de area en la prueba de enmascarado.

Pregunta del revisor: la caja del ave ocupa ~58 % del recorte y ~36 % de la foto completa, asi que un modelo de
recorte "ve" menos fondo. La diferencia en 'solo fondo' entre condiciones podria deberse al area y no a lo aprendido.

Control: se evalua CADA modelo (las cinco condiciones) con LAS DOS vistas, la suya y la otra. Con la misma vista,
todos los modelos reciben exactamente las mismas imagenes con exactamente el mismo fondo disponible, de modo que
cualquier diferencia en 'solo fondo' se debe al modelo y no al area.

Ademas guarda la prediccion de cada imagen (para comparar modelos sobre las mismas imagenes con McNemar).

Salidas en resultados/explicabilidad/:
  control_area_por_corrida.csv        modelo, condicion, seed, vista_entrenamiento, vista_evaluacion, variante,
                                      accuracy, macro_f1, area_caja (% de la entrada que ocupa la caja)
  control_area_predicciones.csv.gz    una fila por imagen y corrida y vista: real, original, solo_ave, solo_fondo
Uso:
  python 13_control_area.py                     (3 arquitecturas, semillas 0-9; las que no tengan pesos se saltan)
  python 13_control_area.py --modelos mobilenet_v3_large --semillas 0     (prueba rapida, ~1 minuto)
"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from comun import CONDICIONES, cargar_config, ruta_pesos, seleccionar_test

ent = importlib.import_module("03_entrenar")
exp = importlib.import_module("06_explicabilidad")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"])
    ap.add_argument("--semillas", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--test", default="test_limpio", choices=["test_limpio", "test_completo"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    E = cfg["entrenamiento"]; n = E["img"]
    res = Path(cfg["resultados"]); salida = res / "explicabilidad"; salida.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(res / "splits.csv", low_memory=False)
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    clases = sorted(df["clase"].unique()); ids = {c: i for i, c in enumerate(clases)}
    prueba = seleccionar_test(df, args.test)
    prueba = prueba[prueba["con_ave"]].reset_index(drop=True)
    print(f"{args.test}: {len(prueba)} imagenes con caja | dispositivo {dispositivo}")

    cargadores = {}
    for vista in ("completa", "recorte"):
        _, tf_eval = ent.transformaciones(vista, n)
        cargadores[vista] = DataLoader(exp.AvesConCaja(prueba, vista, cfg["data_out"], ids, tf_eval, n),
                                       batch_size=E["batch"], num_workers=E["workers"])

    filas, preds_todas = [], []
    for modelo_nombre in args.modelos:
        for cond, (_, vista_ent) in CONDICIONES.items():
            for seed in args.semillas:
                pesos = ruta_pesos(cfg, "modelos") / f"{cond}__{modelo_nombre}__s{seed}.pt"
                if not pesos.exists():
                    print(f"  (faltan pesos: {pesos.name})"); continue
                modelo = ent.crear_modelo(modelo_nombre, len(clases))
                modelo.load_state_dict(torch.load(pesos, map_location="cpu"))
                modelo.to(dispositivo).eval()
                for vista_ev, cargador in cargadores.items():
                    ys, idxs, p = [], [], {v: [] for v in exp.VARIANTES}
                    area = []
                    with torch.no_grad():
                        for x, y, cajas, idx in cargador:
                            x = x.to(dispositivo)
                            m = exp.mascara_caja(cajas, n, dispositivo)
                            p["original"] += modelo(x).argmax(1).tolist()
                            p["solo_ave"] += modelo(x * m).argmax(1).tolist()
                            p["solo_fondo"] += modelo(x * (1 - m)).argmax(1).tolist()
                            ys += y.tolist(); idxs += idx.tolist()
                            area += m.flatten(1).mean(1).tolist()
                    ys = np.array(ys)
                    for v in exp.VARIANTES:
                        r = ent.metricas(ys, np.array(p[v]), len(clases))
                        filas.append(dict(modelo=modelo_nombre, condicion=cond, seed=seed, vista_entrenamiento=vista_ent,
                                          vista_evaluacion=vista_ev, variante=v, accuracy=100 * r["accuracy"],
                                          macro_f1=100 * r["macro_f1"], area_caja=100 * float(np.mean(area))))
                    preds_todas.append(pd.DataFrame(dict(modelo=modelo_nombre, condicion=cond, seed=seed, vista_evaluacion=vista_ev,
                                                         archivo=prueba.loc[idxs, "archivo"].values, real=ys,
                                                         original=p["original"], solo_ave=p["solo_ave"], solo_fondo=p["solo_fondo"])))
                    sf = filas[-1]["accuracy"]
                    print(f"  {modelo_nombre:20s} {cond:22s} s{seed} | entrada {vista_ev:8s} | solo fondo {sf:5.1f} % "
                          f"(caja = {filas[-1]['area_caja']:4.1f} % de la entrada)", flush=True)
                del modelo

    if not filas:
        raise SystemExit("No se encontro ningun modelo entrenado.")
    t = pd.DataFrame(filas)
    t.to_csv(salida / "control_area_por_corrida.csv", index=False)
    pd.concat(preds_todas).to_csv(salida / "control_area_predicciones.csv.gz", index=False, compression="gzip")
    r = t[t.variante == "solo_fondo"].groupby(["modelo", "vista_evaluacion", "condicion"])["accuracy"].agg(["mean", "std", "count"]).round(1)
    pd.set_option("display.width", 200)
    print("\nExactitud con solo el fondo (%), por vista de evaluacion:\n", r.to_string())


if __name__ == "__main__":
    main()
