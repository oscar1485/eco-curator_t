#!/usr/bin/env python3
"""Paso 18: panel de ejemplos Grad-CAM para el articulo (misma fotografia vista por cada condicion).

Reemplaza el panel que dibujaba 06_explicabilidad.py. Diferencias:
  - solo fotografias que pueden publicarse: iNaturalist con licencia CC0 o CC BY segun datos/imagenes.csv;
  - una sola ave detectada y caja de al menos el 10 % de la imagen, para que el ave se distinga;
  - primera columna con la fotografia sin mapa (el ave se ve antes que la activacion) y mapa mas transparente;
  - filas de dos tipos, indicadas en la figura:
      aleatorias : una por especie, elegidas con semilla fija;
      criterio   : fotografias en que el modelo A acierta la especie con SOLO EL FONDO y el modelo C no, ambos
                   evaluados con la misma vista (foto completa), es decir, con el mismo fondo disponible; se toman
                   las de mayor probabilidad de A para la especie correcta con solo el fondo. El criterio usa la
                   prueba de enmascarado y no la fraccion de Grad-CAM fuera de la caja, que depende del area de la
                   caja (mucho menor en la foto completa que en el recorte) y elegiria fotos con cajas pequenas.
El mapa de Grad-CAM se calcula sobre toda la imagen que ve el modelo; la caja blanca es solo una referencia.

Escribe en resultados/explicabilidad/: fig14_panel_gradcam_<modelo>_<idioma>.png/.pdf (Figura 14) y creditos_panel_gradcam.csv
Uso:  python 18_panel_gradcam.py --idioma es        (y --idioma en)
"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from comun import CONDICIONES, cargar_config, fotografias_publicables, ruta_pesos, seleccionar_test

ent = importlib.import_module("03_entrenar")
exp = importlib.import_module("06_explicabilidad")

NOMBRE_ARQ = {"mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}
TX = {
    "es": {"foto": "Fotografía", "cond": {"A_cruda_completa": "A · cruda,\nfoto completa", "B_recorte": "B · solo\nrecorte",
                                         "C_curada": "C · curada", "D_control_aleatorio": "D · control\naleatorio",
                                         "E_filtrada_completa": "E · filtrada,\nfoto completa"},
           "aleatoria": "ejemplo al azar", "criterio": "A acierta con solo el\nfondo y C no",
           "acierta": "acierta", "falla": "falla"},
    "en": {"foto": "Photograph", "cond": {"A_cruda_completa": "A · raw,\nfull photo", "B_recorte": "B · crop\nonly",
                                         "C_curada": "C · curated", "D_control_aleatorio": "D · random\ncontrol",
                                         "E_filtrada_completa": "E · filtered,\nfull photo"},
           "aleatoria": "random example", "criterio": "A correct with background\nonly and C not",
           "acierta": "correct", "falla": "wrong"},
}


def mapas(modelo, capa, filas, vista, cfg, ids, n, disp):
    """Grad-CAM, prediccion, caja e imagen (des-normalizada) de cada fila, con la vista indicada."""
    _, tf_eval = ent.transformaciones(vista, n)
    datos = DataLoader(exp.AvesConCaja(filas, vista, cfg["data_out"], ids, tf_eval, n), batch_size=32, num_workers=0)
    media = torch.tensor(ent.MEDIA, device=disp)[None, :, None, None]
    desv = torch.tensor(ent.DESV, device=disp)[None, :, None, None]
    out = []
    for x, y, cajas, _ in datos:
        x, y = x.to(disp), y.to(disp)
        cam, logits = exp.gradcam(modelo, capa, x, y)
        m = exp.mascara_caja(cajas, n, disp)[:, 0]
        total = cam.flatten(1).sum(1).clamp(min=1e-12)
        fuera = 1 - (cam * m).flatten(1).sum(1) / total
        fotos = (x * desv + media).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        for k in range(len(y)):
            out.append({"cam": cam[k].cpu().numpy(), "pred": int(logits[k].argmax()), "y": int(y[k]),
                        "caja": cajas[k].tolist(), "foto": fotos[k], "fuera": float(fuera[k])})
    return out


def solo_fondo(modelo, filas, cfg, ids, n, disp):
    """Prueba de enmascarado con la foto completa: probabilidad de la especie correcta y acierto con la caja cubierta."""
    _, tf_eval = ent.transformaciones("completa", n)
    datos = DataLoader(exp.AvesConCaja(filas, "completa", cfg["data_out"], ids, tf_eval, n), batch_size=32, num_workers=0)
    prob, ok = [], []
    with torch.no_grad():
        for x, y, cajas, _ in datos:
            x, y = x.to(disp), y.to(disp)
            m = exp.mascara_caja(cajas, n, disp)
            p = torch.softmax(modelo(x * (1 - m)), 1)
            prob += p.gather(1, y[:, None])[:, 0].tolist()
            ok += (p.argmax(1) == y).tolist()
    return np.array(prob), np.array(ok, dtype=bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="mobilenet_v3_large")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--aleatorias", type=int, default=4)
    ap.add_argument("--criterio", type=int, default=2)
    ap.add_argument("--area-min", type=float, default=0.10)
    ap.add_argument("--idioma", default="es", choices=["es", "en"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    t = TX[args.idioma]

    cfg = cargar_config(args.config)
    n = cfg["entrenamiento"]["img"]
    res = Path(cfg["resultados"])
    salida = res / "explicabilidad"
    salida.mkdir(parents=True, exist_ok=True)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(res / "splits.csv")
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    clases = sorted(df["clase"].unique())
    ids = {c: i for i, c in enumerate(clases)}
    lista = fotografias_publicables()
    prueba = seleccionar_test(df, "test_limpio")
    cand = prueba[prueba["con_ave"] & (prueba["n_aves"] == 1) & (prueba["area_ratio"] >= args.area_min)
                  & prueba["ruta_recorte"].ne("") & prueba["archivo"].isin(lista.index)].reset_index(drop=True)
    print(f"Candidatas (test limpio, una sola ave, caja >= {100 * args.area_min:.0f} %, CC0/CC BY): {len(cand)}")

    conds = list(CONDICIONES)
    modelos = {}
    for c in conds:
        m = ent.crear_modelo(args.modelo, len(clases))
        m.load_state_dict(torch.load(ruta_pesos(cfg, "modelos") / f"{c}__{args.modelo}__s{args.semilla}.pt", map_location="cpu"))
        modelos[c] = m.to(disp).eval()

    # filas por criterio: A acierta con solo el fondo y C no, los dos con la foto completa (mismo fondo disponible)
    capa = lambda c: exp.capa_objetivo(modelos[c], args.modelo)
    pA, okA = solo_fondo(modelos["A_cruda_completa"], cand, cfg, ids, n, disp)
    _, okC = solo_fondo(modelos["C_curada"], cand, cfg, ids, n, disp)
    puntaje = np.where(okA & ~okC, pA, -np.inf)
    print(f"Fotografias en que A acierta con solo el fondo y C no (misma vista): {int(np.isfinite(puntaje).sum())}")
    elegidas, tipo = [], []
    for i in np.argsort(-puntaje):
        if len(elegidas) == args.criterio:
            break
        if np.isfinite(puntaje[i]) and cand.loc[i, "clase"] not in {cand.loc[j, "clase"] for j in elegidas}:
            elegidas.append(int(i)); tipo.append("criterio")
    # filas aleatorias: una por especie, especies distintas de las ya elegidas
    rng = np.random.default_rng(args.semilla)
    usadas = {cand.loc[j, "clase"] for j in elegidas}
    for e in rng.permutation(sorted(set(cand["clase"]) - usadas))[: args.aleatorias]:
        elegidas.append(int(rng.choice(cand.index[cand["clase"] == e]))); tipo.append("aleatoria")
    orden = sorted(range(len(elegidas)), key=lambda k: (tipo[k] != "aleatoria", k))
    elegidas, tipo = [elegidas[k] for k in orden], [tipo[k] for k in orden]
    sel = cand.loc[elegidas].reset_index(drop=True)

    res_c = {c: mapas(modelos[c], capa(c), sel, CONDICIONES[c][1], cfg, ids, n, disp) for c in conds}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ejes = plt.subplots(len(sel), len(conds) + 1, figsize=(2.15 * (len(conds) + 1), 2.3 * len(sel)), squeeze=False)
    for fi in range(len(sel)):
        for ci in range(len(conds) + 1):
            ax = ejes[fi, ci]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            r = res_c[conds[0]][fi] if ci == 0 else res_c[conds[ci - 1]][fi]
            a, b, c, d = r["caja"]
            ax.imshow(r["foto"])
            if ci > 0:
                ax.imshow(r["cam"] / (r["cam"].max() + 1e-12), cmap="inferno", alpha=0.38, vmin=0, vmax=1)
                ok = r["pred"] == r["y"]
                ax.set_xlabel(t["acierta"] if ok else f"{t['falla']}: {clases[r['pred']].capitalize()}", fontsize=7, color="#333333")
            else:
                ax.set_xlabel(t[tipo[fi]], fontsize=6.5, color="#555555")
            ax.add_patch(Rectangle((a, b), c - a, d - b, fill=False, edgecolor="white", linewidth=1.1))
            if fi == 0:
                ax.set_title(t["foto"] if ci == 0 else t["cond"][conds[ci - 1]], fontsize=8)
            if ci == 0:
                ax.set_ylabel(sel.loc[fi, "clase"].capitalize().replace(" ", "\n"), fontsize=7.5, style="italic")
    fig.tight_layout()
    base = salida / f"fig14_panel_gradcam_{args.modelo}_{args.idioma}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=300)
    cred = lista.loc[sel["archivo"], ["autor", "licencia", "atribucion", "url_referencia"]].reset_index()
    cred.insert(0, "clase", sel["clase"].values)
    cred.insert(1, "fila", tipo)
    cred.to_csv(salida / "creditos_panel_gradcam.csv", index=False)
    print(f"Panel: {base}.png\nCreditos: {salida / 'creditos_panel_gradcam.csv'}")
    print(cred.to_string(index=False))


if __name__ == "__main__":
    main()
