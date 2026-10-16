#!/usr/bin/env python3
"""Paso 6: explicabilidad. Responde: el modelo reconoce EL AVE o el entorno de la foto?

Usa los pesos ya entrenados (no reentrena) y la caja del ave que YOLO dejo en el manifiesto.
Sobre el test comun calcula, para cada condicion y semilla:

  1. Pruebas de enmascarado (evidencia causal)
       original    : la imagen tal como la ve el modelo
       solo_ave    : se borra todo lo que queda FUERA de la caja del ave
       solo_fondo  : se borra la caja del ave y queda solo el entorno
     Si "solo_fondo" sigue acertando muy por encima del azar, el modelo usa el contexto.

  2. Grad-CAM cuantitativo
       energia_en_caja : fraccion de la activacion que cae dentro de la caja del ave
       area_caja       : fraccion de la imagen que ocupa la caja
       concentracion   : energia_en_caja / area_caja   (>1 = mira el ave mas de lo esperable por azar)

  3. Un panel de ejemplos Grad-CAM (misma foto vista por cada condicion) para el articulo.

Salidas en resultados/explicabilidad/.
Uso:  python 06_explicabilidad.py                      (mobilenet_v3_large, semillas 0 1 2)
      python 06_explicabilidad.py --modelo convnext_tiny --semillas 0 --ejemplos 8
"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from comun import CONDICIONES, cargar_config, ruta_pesos, ruta_vista, seleccionar_test

ent = importlib.import_module("03_entrenar")          # reutiliza crear_modelo, transformaciones, metricas
VARIANTES = ("original", "solo_ave", "solo_fondo")


def desplazamiento(centro, largo, lado):
    """Misma logica que 01_extraer.recorte_cuadrado: origen del recorte en coordenadas de la foto."""
    if lado >= largo:
        return -((lado - largo) // 2)
    a = int(round(centro - lado / 2))
    return min(max(a, 0), largo - lado)


class AvesConCaja(Dataset):
    """Devuelve la imagen ya transformada y la caja del ave en coordenadas de la entrada de la red."""

    def __init__(self, filas, vista, data_out, clase_a_id, tf, img):
        self.f = filas.reset_index(drop=True)
        self.vista, self.data_out, self.ids, self.tf, self.img = vista, data_out, clase_a_id, tf, img

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        r = self.f.iloc[i]
        hay_recorte = isinstance(r["ruta_recorte"], str) and r["ruta_recorte"] != ""
        vista = self.vista if (self.vista == "completa" or hay_recorte) else "completa"
        with Image.open(ruta_vista(r, vista, self.data_out)) as im:
            im = im.convert("RGB")
            w, h = im.size
            x = self.tf(im)
        x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])
        W, H = float(r["ancho"]), float(r["alto"])
        n = self.img
        if vista == "recorte":                           # caja -> recorte guardado -> entrada (redimension directa)
            lado = int(r["lado_recorte"])
            ox = desplazamiento((x1 + x2) / 2, int(W), lado)
            oy = desplazamiento((y1 + y2) / 2, int(H), lado)
            ex, ey = n / lado, n / lado
            caja = [(x1 - ox) * ex, (y1 - oy) * ey, (x2 - ox) * ex, (y2 - oy) * ey]
        else:                                            # caja -> foto reducida -> lado corto a 256 -> recorte central
            corto = int(round(n * 256 / 224))
            e = corto / min(w, h)
            wr, hr = (corto, int(h * e)) if w <= h else (int(w * e), corto)
            izq, arr = int(round((wr - n) / 2.0)), int(round((hr - n) / 2.0))
            fx, fy = wr / W, hr / H
            caja = [x1 * fx - izq, y1 * fy - arr, x2 * fx - izq, y2 * fy - arr]
        caja = [int(round(min(max(v, 0), n))) for v in caja]
        return x, self.ids[r["clase"]], torch.tensor(caja), i


def mascara_caja(cajas, n, dispositivo):
    m = torch.zeros((len(cajas), 1, n, n), device=dispositivo)
    for k, (a, b, c, d) in enumerate(cajas.tolist()):
        if c > a and d > b:
            m[k, :, b:d, a:c] = 1.0
    return m


def capa_objetivo(modelo, nombre):
    return modelo.layer4 if nombre == "resnet50" else modelo.features[-1]


def gradcam(modelo, capa, x, y):
    """Grad-CAM de la clase verdadera. Devuelve mapas (B, H, W) >= 0 y los logits."""
    guardado = {}
    gancho = capa.register_forward_hook(lambda m, i, o: guardado.__setitem__("a", o))
    try:
        with torch.enable_grad():
            logits = modelo(x)
            a = guardado["a"]
            grad = torch.autograd.grad(logits.gather(1, y[:, None]).sum(), a)[0]
        pesos = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((pesos * a).sum(dim=1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    finally:
        gancho.remove()
    return cam, logits.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="mobilenet_v3_large")
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--condiciones", nargs="+", default=list(CONDICIONES))
    ap.add_argument("--test", default="test_limpio", choices=["test_limpio", "test_completo"])
    ap.add_argument("--ejemplos", type=int, default=6, help="filas del panel Grad-CAM")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    E = cfg["entrenamiento"]
    n = E["img"]
    res = Path(cfg["resultados"])
    salida = res / "explicabilidad"
    salida.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(res / "splits.csv")
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    clases = sorted(df["clase"].unique())
    ids = {c: i for i, c in enumerate(clases)}
    prueba = seleccionar_test(df, args.test)
    prueba = prueba[prueba["con_ave"]].reset_index(drop=True)        # hace falta la caja del ave
    print(f"{args.test}: {len(prueba)} imagenes con caja | {len(clases)} clases | azar = {100 / len(clases):.1f} %")

    # Fotos del panel: una por especie, elegidas con semilla fija (no a ojo)
    rng = np.random.default_rng(0)
    especies = rng.permutation(clases)[: args.ejemplos]
    panel_idx = [int(rng.choice(prueba.index[prueba["clase"] == e])) for e in especies]
    panel = {}                                            # (condicion, idx) -> (imagen, cam, caja, pred)

    media = torch.tensor(ent.MEDIA, device=dispositivo)[None, :, None, None]
    desv = torch.tensor(ent.DESV, device=dispositivo)[None, :, None, None]
    filas_m, filas_g, filas_c = [], [], []

    for cond in args.condiciones:
        _, vista = CONDICIONES[cond]
        _, tf_eval = ent.transformaciones(vista, n)
        cargador = DataLoader(AvesConCaja(prueba, vista, cfg["data_out"], ids, tf_eval, n),
                              batch_size=E["batch"], num_workers=E["workers"])
        for seed in args.semillas:
            pesos = ruta_pesos(cfg, "modelos") / f"{cond}__{args.modelo}__s{seed}.pt"
            if not pesos.exists():
                print(f"  (faltan pesos: {pesos.name})")
                continue
            modelo = ent.crear_modelo(args.modelo, len(clases))
            modelo.load_state_dict(torch.load(pesos, map_location="cpu"))
            modelo.to(dispositivo).eval()
            capa = capa_objetivo(modelo, args.modelo)

            ys, preds = [], {v: [] for v in VARIANTES}
            energia, area = [], []
            for x, y, cajas, idx in cargador:
                x, y = x.to(dispositivo), y.to(dispositivo)
                m = mascara_caja(cajas, n, dispositivo)
                cam, logits = gradcam(modelo, capa, x, y)
                with torch.no_grad():
                    p_ave = modelo(x * m).argmax(1)               # 0 = color medio tras normalizar
                    p_fondo = modelo(x * (1 - m)).argmax(1)
                ys += y.tolist()
                preds["original"] += logits.argmax(1).tolist()
                preds["solo_ave"] += p_ave.tolist()
                preds["solo_fondo"] += p_fondo.tolist()
                total = cam.flatten(1).sum(1)
                dentro = (cam * m[:, 0]).flatten(1).sum(1)
                energia += torch.where(total > 0, dentro / total.clamp(min=1e-12), torch.full_like(total, float("nan"))).tolist()
                area += m.flatten(1).mean(1).tolist()
                if seed == args.semillas[0]:
                    for k, i in enumerate(idx.tolist()):
                        if i in panel_idx:
                            foto = (x[k:k + 1] * desv + media).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                            panel[(cond, i)] = (foto, cam[k].cpu().numpy(), cajas[k].tolist(), int(logits[k].argmax()))

            ys = np.array(ys)
            for v in VARIANTES:
                r = ent.metricas(ys, np.array(preds[v]), len(clases))
                filas_m.append({"modelo": args.modelo, "condicion": cond, "seed": seed, "variante": v,
                                "accuracy": 100 * r["accuracy"], "macro_f1": 100 * r["macro_f1"]})
                for c, rec, sop in zip(clases, r["recall_por_clase"], r["soporte_por_clase"]):
                    filas_c.append({"modelo": args.modelo, "condicion": cond, "seed": seed, "variante": v,
                                    "clase": c, "recall": 100 * rec, "n": sop})
            energia, area = np.array(energia), np.array(area)
            ok = ~np.isnan(energia) & (area > 0)
            filas_g.append({"modelo": args.modelo, "condicion": cond, "seed": seed,
                            "energia_en_caja": 100 * energia[ok].mean(), "area_caja": 100 * area[ok].mean(),
                            "concentracion": float((energia[ok] / area[ok]).mean()), "n": int(ok.sum())})
            ult = {f["variante"]: f["accuracy"] for f in filas_m[-3:]}
            print(f"  {cond:22s} s{seed}  original {ult['original']:5.1f}  solo ave {ult['solo_ave']:5.1f}  "
                  f"solo fondo {ult['solo_fondo']:5.1f}  | energia en caja {filas_g[-1]['energia_en_caja']:5.1f} %  "
                  f"(caja = {filas_g[-1]['area_caja']:4.1f} % de la imagen)")
            del modelo

    if not filas_m:
        raise SystemExit("No se encontro ningun modelo entrenado.")
    pm, pg = pd.DataFrame(filas_m), pd.DataFrame(filas_g)
    pm.to_csv(salida / f"enmascarado_por_corrida_{args.modelo}.csv", index=False)
    pg.to_csv(salida / f"gradcam_por_corrida_{args.modelo}.csv", index=False)
    pd.DataFrame(filas_c).to_csv(salida / f"enmascarado_por_clase_{args.modelo}.csv", index=False)
    rm = pm.groupby(["condicion", "variante"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(2)
    rg = pg.groupby("condicion")[["energia_en_caja", "area_caja", "concentracion"]].agg(["mean", "std"]).round(2)
    rm.to_csv(salida / f"enmascarado_resumen_{args.modelo}.csv")
    rg.to_csv(salida / f"gradcam_resumen_{args.modelo}.csv")
    pd.set_option("display.width", 200)
    print("\n", rm.to_string(), "\n\n", rg.to_string())

    # ------------------------------------------------------------------ panel de ejemplos
    conds = [c for c in args.condiciones if any(k[0] == c for k in panel)]
    if conds:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        fig, ejes = plt.subplots(len(panel_idx), len(conds), figsize=(2.3 * len(conds), 2.45 * len(panel_idx)), squeeze=False)
        for fi, i in enumerate(panel_idx):
            real = prueba.loc[i, "clase"]
            for ci, cond in enumerate(conds):
                ax = ejes[fi, ci]
                ax.set_xticks([]); ax.set_yticks([])
                for lado in ax.spines.values():
                    lado.set_visible(False)
                if (cond, i) not in panel:
                    continue
                foto, cam, (a, b, c, d), pred = panel[(cond, i)]
                ax.imshow(foto)
                ax.imshow(cam / (cam.max() + 1e-12), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
                ax.add_patch(Rectangle((a, b), c - a, d - b, fill=False, edgecolor="white", linewidth=1.2))
                acierto = clases[pred] == real
                ax.set_xlabel(("acierta" if acierto else "falla: " + clases[pred].title())[:30], fontsize=7,
                              color="#333333")
                if fi == 0:
                    ax.set_title(cond.replace("_", " "), fontsize=8.5)
                if ci == 0:
                    ax.set_ylabel(real.title().replace(" ", "\n"), fontsize=7.5, style="italic")
        fig.suptitle(f"Grad-CAM de la clase verdadera · {args.modelo} · semilla {args.semillas[0]} · caja blanca = ave (YOLOv8)",
                     fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        for ext in ("png", "pdf"):
            fig.savefig(salida / f"panel_gradcam_{args.modelo}.{ext}", dpi=300)
        print(f"\nPanel: {salida / f'panel_gradcam_{args.modelo}.png'}")
    print(f"Tablas en {salida}")


if __name__ == "__main__":
    main()
