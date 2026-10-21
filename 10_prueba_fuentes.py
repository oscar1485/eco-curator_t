#!/usr/bin/env python3
"""Paso 10: prueba entre fuentes (generalizacion fuera de la fuente de entrenamiento).

Pregunta: un modelo entrenado con recortes, ¿pierde menos exactitud que uno entrenado con fotos
completas cuando se evalua con fotografias de OTRA fuente (otros fotografos, camaras y lugares)?

Diseno
  - Especies con suficientes fotos en las dos fuentes (Macaulay Library e iNaturalist).
  - Se entrena SOLO con Macaulay Library y se evalua:
        test_misma_fuente : particion de prueba de Macaulay Library (como en el articulo)
        test_otra_fuente  : todas las fotos de iNaturalist de esas especies
  - Se quitan de iNaturalist las fotos casi identicas a alguna de Macaulay (la misma foto subida
    a las dos plataformas), para que la prueba sea realmente de otra fuente.
  - Todas las condiciones usan las mismas fotos (las que tienen ave detectada), de modo que solo
    cambia lo que ve el modelo:
        completa : foto completa
        recorte  : recorte del ave
        curada   : recorte, solo fotos aceptadas por el curador
  - Mismo numero de pasos por epoca para todas, como en 03_entrenar.py.

Uso
  python 10_prueba_fuentes.py --solo-datos                  (resumen de especies e imagenes, sin GPU)
  python 10_prueba_fuentes.py                               (3 condiciones x 3 semillas, MobileNetV3-Large)
  python 10_prueba_fuentes.py --modelos mobilenet_v3_large efficientnet_b0 convnext_tiny
Salidas en resultados/prueba_fuentes/: prueba_fuentes.log (todo lo que sale por pantalla), seleccion.csv,
una carpeta por corrida (metricas.json, historial.csv, predicciones) y resumen.csv / resumen_por_corrida.csv.
Se puede interrumpir y relanzar: las corridas terminadas no se repiten.
"""
import argparse
import importlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from comun import cargar_config, ruta_pesos, hamming_matriz, fuente_por_archivo

CONDS = {"completa": "completa", "recorte": "recorte", "curada": "recorte"}


def u64(serie):
    return np.array([int(h, 16) for h in serie], dtype=np.uint64)


def preparar(df, min_ml, min_inat, umbral_global, umbral_recorte):
    """Devuelve (fotos de las especies elegidas con columna 'uso', tabla resumen)."""
    df = df[df["con_ave"]].copy()
    df["fuente"] = fuente_por_archivo(df["archivo"])   # plataforma segun datos/imagenes.csv
    cuenta = df.groupby(["clase", "fuente"]).size().unstack(fill_value=0)
    for c in ("Macaulay", "iNaturalist"):
        if c not in cuenta:
            cuenta[c] = 0
    elegidas = sorted(cuenta.index[(cuenta["Macaulay"] >= min_ml) & (cuenta["iNaturalist"] >= min_inat)])
    df = df[df["clase"].isin(elegidas)].copy()
    df["uso"] = ""
    ml = df["fuente"] == "Macaulay"
    df.loc[ml, "uso"] = df.loc[ml, "particion"].map({"train": "train", "val": "val", "test": "test_misma_fuente"})
    # iNaturalist: se descartan las fotos casi identicas a alguna de Macaulay de la misma especie
    df["descartada_por_duplicado"] = False
    for clase in elegidas:
        a = df[(df["clase"] == clase) & ml]
        b = df[(df["clase"] == clase) & ~ml]
        dg = hamming_matriz(u64(b["phash_global"]), u64(a["phash_global"])).min(axis=1)
        dr = hamming_matriz(u64(b["phash_recorte"]), u64(a["phash_recorte"])).min(axis=1)
        dup = (dg <= umbral_global) | (dr <= umbral_recorte)
        df.loc[b.index[dup], "descartada_por_duplicado"] = True
        df.loc[b.index[~dup], "uso"] = "test_otra_fuente"
    filas = []
    for clase in elegidas:
        s = df[df["clase"] == clase]
        filas.append({"clase": clase,
                      "train": int((s["uso"] == "train").sum()), "train_curadas": int(((s["uso"] == "train") & s["curada"]).sum()),
                      "val": int((s["uso"] == "val").sum()), "test_misma_fuente": int((s["uso"] == "test_misma_fuente").sum()),
                      "test_otra_fuente": int((s["uso"] == "test_otra_fuente").sum()),
                      "inat_duplicadas_de_macaulay": int(s["descartada_por_duplicado"].sum())})
    resumen = pd.DataFrame(filas)
    if len(resumen):
        resumen.loc[len(resumen)] = ["TOTAL"] + resumen.iloc[:, 1:].sum().tolist()
    return df, resumen


def seleccionar(df, cond, uso):
    d = df[df["uso"] == uso]
    if cond == "curada" and uso in ("train", "val"):
        d = d[d["curada"]]
    return d


def entrenar(df, cond, modelo_nombre, seed, cfg, salida_base, rehacer=False):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    ent = importlib.import_module("03_entrenar")

    E = cfg["entrenamiento"]
    nombre = f"{cond}__{modelo_nombre}__s{seed}"
    salida = salida_base / nombre
    if (salida / "metricas.json").exists() and not rehacer:
        print(f"Ya existe {nombre}")
        return json.loads((salida / "metricas.json").read_text(encoding="utf-8"))
    salida.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = disp.type == "cuda"

    clases = sorted(df["clase"].unique())
    cid = {c: i for i, c in enumerate(clases)}
    vista = CONDS[cond]
    tf_e, tf_v = ent.transformaciones(vista, E["img"])
    f_tr, f_va = seleccionar(df, cond, "train"), seleccionar(df, cond, "val")
    pasos_epoca = math.ceil(len(seleccionar(df, "completa", "train")) / E["batch"])
    pasos_total, pasos_warm = pasos_epoca * E["epocas"], pasos_epoca * E["epocas_warmup"]
    kw = dict(num_workers=E["workers"], pin_memory=amp, persistent_workers=E["workers"] > 0)
    g = torch.Generator(); g.manual_seed(seed)
    c_tr = DataLoader(ent.Aves(f_tr, vista, cfg["data_out"], cid, tf_e), batch_size=E["batch"], shuffle=True,
                      drop_last=len(f_tr) > E["batch"], generator=g, **kw)
    c_va = DataLoader(ent.Aves(f_va, vista, cfg["data_out"], cid, tf_v), batch_size=E["batch"] * 2, **kw)
    m = ent.crear_modelo(modelo_nombre, len(clases)).to(disp)
    opt = torch.optim.AdamW(m.parameters(), lr=E["lr"], weight_decay=E["weight_decay"])
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda p: (p + 1) / pasos_warm if p < pasos_warm else
                                              0.5 * (1 + math.cos(math.pi * (p - pasos_warm) / max(1, pasos_total - pasos_warm))))
    perdida = nn.CrossEntropyLoss(label_smoothing=E["label_smoothing"])
    esc = torch.amp.GradScaler(enabled=amp)
    print(f"{nombre} | train={len(f_tr)} val={len(f_va)} | {len(clases)} especies | {pasos_epoca} pasos/epoca")

    def infinito():
        while True:
            for lote in c_tr:
                yield lote
    flujo, mejor, mejor_ep, historial = infinito(), -1.0, 0, []
    pesos = ruta_pesos(cfg, "modelos_fuentes") / f"{nombre}.pt"
    pesos.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for ep in range(1, E["epocas"] + 1):
        m.train()
        for _ in range(pasos_epoca):
            x, y, _ = next(flujo)
            x, y = x.to(disp, non_blocking=True), y.to(disp, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=disp.type, enabled=amp):
                loss = perdida(m(x), y)
            esc.scale(loss).backward(); esc.step(opt); esc.update(); plan.step()
        yv, pv, _, _ = ent.predecir(m, c_va, disp, amp)
        mv = ent.metricas(yv, pv, len(clases))
        f1 = mv["macro_f1"]
        historial.append({"epoca": ep, "val_accuracy": round(mv["accuracy"], 4), "val_macro_f1": round(f1, 4),
                          "minutos": round((time.time() - t0) / 60, 1)})
        print(f"   epoca {ep}: val macro-F1 {f1:.4f} ({historial[-1]['minutos']} min)", flush=True)
        if f1 > mejor:
            mejor, mejor_ep = f1, ep
            torch.save(m.state_dict(), pesos)
        elif ep - mejor_ep >= E["paciencia"]:
            break
    m.load_state_dict(torch.load(pesos, map_location=disp))
    res = {"condicion": cond, "modelo": modelo_nombre, "seed": seed, "vista": vista, "clases": clases,
           "n_train": len(f_tr), "mejor_epoca": mejor_ep, "minutos": round((time.time() - t0) / 60, 1), "tests": {}}
    for uso in ("test_misma_fuente", "test_otra_fuente"):
        for sub, filtro in (("todas", None), ("curadas", True)):
            f_te = df[df["uso"] == uso]
            if filtro:
                f_te = f_te[f_te["curada"]]
            ds = ent.Aves(f_te, vista, cfg["data_out"], cid, tf_v)
            y, p, c, idx = ent.predecir(m, DataLoader(ds, batch_size=E["batch"] * 2, **kw), disp, amp)
            met = ent.metricas(y, p, len(clases))
            res["tests"][f"{uso}__{sub}"] = met
            pd.DataFrame({"origen": [ds.origen[i] for i in idx], "real": [clases[i] for i in y],
                          "predicha": [clases[i] for i in p]}).to_csv(salida / f"predicciones_{uso}__{sub}.csv", index=False)
            print(f"   {uso} ({sub}): n={met['n']} accuracy={met['accuracy']:.4f} macro-F1={met['macro_f1']:.4f}")
    pd.DataFrame(historial).to_csv(salida / "historial.csv", index=False)
    (salida / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def resumir(resultados, salida_base):
    """Resume todas las corridas guardadas en salida_base (no solo las de esta ejecucion, para que resumen.csv incluya
    todas las arquitecturas aunque se entrenen en ejecuciones separadas)."""
    guardadas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(salida_base.glob("*/metricas.json"))]
    resultados = guardadas or resultados
    filas = []
    for r in resultados:
        fila = {"modelo": r["modelo"], "condicion": r["condicion"], "seed": r["seed"]}
        for k, v in r["tests"].items():
            fila[f"{k}__acc"] = 100 * v["accuracy"]
            fila[f"{k}__f1"] = 100 * v["macro_f1"]
        for sub in ("todas", "curadas"):
            fila[f"caida_f1__{sub}"] = fila[f"test_misma_fuente__{sub}__f1"] - fila[f"test_otra_fuente__{sub}__f1"]
        filas.append(fila)
    t = pd.DataFrame(filas)
    t.to_csv(salida_base / "resumen_por_corrida.csv", index=False)
    cols = ["test_misma_fuente__todas__f1", "test_otra_fuente__todas__f1", "caida_f1__todas",
            "test_otra_fuente__curadas__f1", "caida_f1__curadas"]
    agg = t.groupby(["modelo", "condicion"])[cols].agg(["mean", "std"]).round(2)
    agg.to_csv(salida_base / "resumen.csv")
    pd.set_option("display.width", 220)
    print("\nMacro-F1 (%), media y desviacion entre semillas:")
    print(agg.to_string())
    print("\nLectura: si 'caida_f1' es menor en recorte/curada que en completa, el modelo de recortes")
    print("generaliza mejor a otra fuente. Compare tambien con la variacion entre semillas.")


class Registro:
    """Escribe lo que sale por pantalla tambien en un archivo de log (se agrega al final si ya existe)."""

    def __init__(self, ruta):
        self.archivo = open(ruta, "a", encoding="utf-8")
        self.pantalla = sys.stdout

    def write(self, texto):
        self.pantalla.write(texto)
        self.archivo.write(texto)
        self.archivo.flush()

    def flush(self):
        self.pantalla.flush()
        self.archivo.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--modelos", nargs="+", default=["mobilenet_v3_large"])
    ap.add_argument("--semillas", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--condiciones", nargs="+", default=list(CONDS), choices=list(CONDS))
    ap.add_argument("--min-macaulay", type=int, default=150, help="fotos minimas de Macaulay por especie")
    ap.add_argument("--min-inat", type=int, default=60, help="fotos minimas de iNaturalist por especie")
    ap.add_argument("--solo-datos", action="store_true", help="solo mostrar la seleccion, sin entrenar")
    ap.add_argument("--rehacer", action="store_true")
    args = ap.parse_args()
    cfg = cargar_config(args.config)
    res = Path(cfg["resultados"])
    salida = res / "prueba_fuentes"
    salida.mkdir(parents=True, exist_ok=True)
    sys.stdout = Registro(salida / "prueba_fuentes.log")
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} | {' '.join(sys.argv[1:]) or '(sin argumentos)'} =====")
    df = pd.read_csv(res / "splits.csv", dtype={"phash_global": str, "phash_recorte": str})
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    F = cfg["filtros"]
    df, resumen = preparar(df, args.min_macaulay, args.min_inat, F.get("hamming_particion", 12), F["hamming_recorte"])
    df.to_csv(salida / "seleccion.csv", index=False)
    print(resumen.to_string(index=False))
    if resumen.empty or len(resumen) < 3:
        raise SystemExit("Menos de 2 especies con fotos suficientes en las dos fuentes; baje --min-macaulay o --min-inat")
    if args.solo_datos:
        return
    resultados = []
    for mod in args.modelos:
        for cond in args.condiciones:
            for s in args.semillas:
                resultados.append(entrenar(df, cond, mod, s, cfg, salida, args.rehacer))
    resumir(resultados, salida)


if __name__ == "__main__":
    main()
