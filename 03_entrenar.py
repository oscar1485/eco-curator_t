#!/usr/bin/env python3
"""Paso 3: entrena UN modelo para UNA condicion y UNA semilla, y lo evalua en los dos tests comunes.

Para que la comparacion sea justa, todas las condiciones reciben el mismo numero de pasos de
optimizacion (los de la condicion de referencia), aunque tengan distinta cantidad de imagenes.

Uso:
  python 03_entrenar.py --condicion C_curada --modelo mobilenet_v3_large --seed 0
  python 03_entrenar.py --condicion C_curada --modelo mobilenet_v3_large --seed 0 --prueba   (2 minutos, solo para ver que corre)
Condiciones: A_cruda_completa  B_recorte  C_curada  D_control_aleatorio  E_filtrada_completa
Modelos:     mobilenet_v3_large  efficientnet_b0  resnet50  convnext_tiny
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from comun import CONDICIONES, TESTS, cargar_config, ruta_pesos, ruta_vista, seleccionar, seleccionar_test

MEDIA, DESV = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def crear_modelo(nombre, n_clases):
    if nombre == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights="IMAGENET1K_V2")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_clases)
    elif nombre == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_clases)
    elif nombre == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V2")
        m.fc = nn.Linear(m.fc.in_features, n_clases)
    elif nombre == "convnext_tiny":
        m = models.convnext_tiny(weights="IMAGENET1K_V1")
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_clases)
    else:
        raise SystemExit(f"Modelo desconocido: {nombre}")
    return m


class Aves(Dataset):
    def __init__(self, filas, vista, data_out, clase_a_id, tf):
        self.rutas = [ruta_vista(f, vista, data_out) for _, f in filas.iterrows()]
        self.y = [clase_a_id[c] for c in filas["clase"]]
        self.origen = filas["origen"].tolist()
        self.tf = tf

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, self.y[i], i


def transformaciones(vista, img):
    entreno = transforms.Compose([
        transforms.RandomResizedCrop(img, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(), transforms.Normalize(MEDIA, DESV),
    ])
    if vista == "recorte":      # el recorte ya es cuadrado y trae su margen: se usa entero
        base = [transforms.Resize((img, img))]
    else:                       # foto completa: protocolo estandar de ImageNet
        base = [transforms.Resize(int(round(img * 256 / 224))), transforms.CenterCrop(img)]
    evaluacion = transforms.Compose(base + [transforms.ToTensor(), transforms.Normalize(MEDIA, DESV)])
    return entreno, evaluacion


def metricas(y, p, n_clases):
    cm = np.zeros((n_clases, n_clases), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    vp = np.diag(cm).astype(float)
    soporte, predichos = cm.sum(1), cm.sum(0)
    recall = np.divide(vp, soporte, out=np.zeros(n_clases), where=soporte > 0)
    precision = np.divide(vp, predichos, out=np.zeros(n_clases), where=predichos > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n_clases), where=(precision + recall) > 0)
    presentes = soporte > 0
    return {
        "n": int(cm.sum()), "accuracy": float(vp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1[presentes].mean()), "balanced_accuracy": float(recall[presentes].mean()),
        "recall_por_clase": recall.round(4).tolist(), "soporte_por_clase": soporte.tolist(),
        "matriz_confusion": cm.tolist(),
    }


@torch.no_grad()
def predecir(modelo, cargador, dispositivo, amp):
    modelo.eval()
    ys, ps, cs, idx = [], [], [], []
    for x, y, i in cargador:
        x = x.to(dispositivo, non_blocking=True)
        with torch.autocast(device_type=dispositivo.type, enabled=amp):
            prob = modelo(x).float().softmax(1)
        c, p = prob.max(1)
        ys += y.tolist(); ps += p.cpu().tolist(); cs += c.cpu().tolist(); idx += i.tolist()
    return np.array(ys), np.array(ps), np.array(cs), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condicion", required=True, choices=list(CONDICIONES))
    ap.add_argument("--modelo", default="mobilenet_v3_large")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=None)
    ap.add_argument("--prueba", action="store_true", help="corrida minima para comprobar que todo funciona")
    ap.add_argument("--rehacer", action="store_true", help="repetir aunque ya exista el resultado")
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    E = cfg["entrenamiento"]
    res = Path(cfg["resultados"])
    nombre = f"{args.condicion}__{args.modelo}__s{args.seed}" + ("__PRUEBA" if args.prueba else "")
    salida = res / "entrenamientos" / nombre
    if (salida / "metricas.json").exists() and not args.rehacer:
        print(f"Ya existe {salida / 'metricas.json'} (usa --rehacer para repetir)")
        return
    salida.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dispositivo.type == "cuda"

    df = pd.read_csv(res / "splits.csv")
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    clases = sorted(df["clase"].unique())
    clase_a_id = {c: i for i, c in enumerate(clases)}
    _, vista = CONDICIONES[args.condicion]
    tf_entreno, tf_eval = transformaciones(vista, E["img"])

    f_train, f_val = seleccionar(df, args.condicion, "train"), seleccionar(df, args.condicion, "val")
    faltan = set(clases) - set(f_train["clase"])
    if faltan:
        raise SystemExit(f"La condicion {args.condicion} deja sin imagenes de entrenamiento a: {sorted(faltan)}")
    n_ref = len(seleccionar(df, E["condicion_referencia_pasos"], "train"))
    pasos_epoca = math.ceil(n_ref / E["batch"])
    epocas, paciencia = E["epocas"], E["paciencia"]
    if args.prueba:
        pasos_epoca, epocas = 20, 2
    pasos_total = pasos_epoca * epocas
    pasos_warmup = pasos_epoca * E["epocas_warmup"]

    kw = dict(num_workers=E["workers"], pin_memory=amp, persistent_workers=E["workers"] > 0)
    g = torch.Generator(); g.manual_seed(args.seed)
    c_train = DataLoader(Aves(f_train, vista, cfg["data_out"], clase_a_id, tf_entreno), batch_size=E["batch"],
                         shuffle=True, drop_last=len(f_train) > E["batch"], generator=g, **kw)
    c_val = DataLoader(Aves(f_val, vista, cfg["data_out"], clase_a_id, tf_eval), batch_size=E["batch"] * 2, **kw)

    modelo = crear_modelo(args.modelo, len(clases)).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=E["lr"], weight_decay=E["weight_decay"])

    def factor_lr(paso):
        if paso < pasos_warmup:
            return (paso + 1) / pasos_warmup
        return 0.5 * (1 + math.cos(math.pi * (paso - pasos_warmup) / max(1, pasos_total - pasos_warmup)))

    plan = torch.optim.lr_scheduler.LambdaLR(opt, factor_lr)
    perdida = nn.CrossEntropyLoss(label_smoothing=E["label_smoothing"])
    try:
        escalador = torch.amp.GradScaler(enabled=amp)
    except AttributeError:                       # versiones antiguas de PyTorch
        escalador = torch.cuda.amp.GradScaler(enabled=amp)

    print(f"{nombre} | {dispositivo} | train={len(f_train)} val={len(f_val)} | clases={len(clases)} | "
          f"{epocas} epocas x {pasos_epoca} pasos (referencia: {n_ref} imagenes)")

    def lotes_infinitos():
        while True:
            for lote in c_train:
                yield lote

    flujo = lotes_infinitos()
    mejor, mejor_epoca, historial = -1.0, 0, []
    pesos = ruta_pesos(cfg, "modelos") / f"{nombre}.pt"      # fuera de la carpeta compartida (son grandes)
    pesos.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for epoca in range(1, epocas + 1):
        modelo.train()
        suma, vistos = 0.0, 0
        for _ in range(pasos_epoca):
            x, y, _i = next(flujo)
            x, y = x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dispositivo.type, enabled=amp):
                loss = perdida(modelo(x), y)
            escalador.scale(loss).backward()
            escalador.step(opt); escalador.update(); plan.step()
            suma += loss.item() * len(y); vistos += len(y)
        yv, pv, _, _ = predecir(modelo, c_val, dispositivo, amp)
        mv = metricas(yv, pv, len(clases))
        historial.append({"epoca": epoca, "loss_train": round(suma / vistos, 4),
                          "val_accuracy": round(mv["accuracy"], 4), "val_macro_f1": round(mv["macro_f1"], 4),
                          "minutos": round((time.time() - t0) / 60, 1)})
        print("  ", historial[-1], flush=True)
        if mv["macro_f1"] > mejor:
            mejor, mejor_epoca = mv["macro_f1"], epoca
            torch.save(modelo.state_dict(), pesos)
        elif epoca - mejor_epoca >= paciencia:
            print(f"   parada temprana (sin mejora desde la epoca {mejor_epoca})")
            break

    modelo.load_state_dict(torch.load(pesos, map_location=dispositivo))
    resultado = {
        "condicion": args.condicion, "modelo": args.modelo, "seed": args.seed, "vista": vista,
        "clases": clases, "n_train": len(f_train), "n_val": len(f_val),
        "mejor_epoca": mejor_epoca, "val_macro_f1": mejor, "pasos_por_epoca": pasos_epoca,
        "parametros_millones": round(sum(p.numel() for p in modelo.parameters()) / 1e6, 2),
        "minutos_entrenamiento": round((time.time() - t0) / 60, 1),
        "gpu": torch.cuda.get_device_name(0) if amp else "CPU", "config": E, "tests": {},
    }
    for t in TESTS:
        f_test = seleccionar_test(df, t)
        ds = Aves(f_test, vista, cfg["data_out"], clase_a_id, tf_eval)
        y, p, c, idx = predecir(modelo, DataLoader(ds, batch_size=E["batch"] * 2, **kw), dispositivo, amp)
        resultado["tests"][t] = metricas(y, p, len(clases))
        with open(salida / f"predicciones_{t}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["origen", "real", "predicha", "confianza"])
            for yi, pi, ci, ii in zip(y, p, c, idx):
                w.writerow([ds.origen[ii], clases[yi], clases[pi], round(float(ci), 4)])
        print(f"   {t}: n={resultado['tests'][t]['n']} accuracy={resultado['tests'][t]['accuracy']:.4f} "
              f"macro-F1={resultado['tests'][t]['macro_f1']:.4f}")

    pd.DataFrame(historial).to_csv(salida / "historial.csv", index=False)
    (salida / "metricas.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Listo: {salida / 'metricas.json'} | pesos en {pesos}")


if __name__ == "__main__":
    main()
