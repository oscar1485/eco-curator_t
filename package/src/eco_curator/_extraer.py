#!/usr/bin/env python3
"""Paso 1 (el unico costoso): recorre las fotos crudas de las especies seleccionadas y, por cada una,
  - detecta el ave con YOLOv8 y guarda el recorte cuadrado (lado <= 512 px, sin deformar),
  - guarda una copia reducida de la foto completa (lado mayor <= 512 px),
  - MIDE nitidez, brillo, pHash global y pHash del recorte,
y lo anota todo en resultados/manifiesto.csv.

Aqui NO se descarta nada: las decisiones (umbrales, duplicados, splits) las toma 02_filtrar_dividir.py
a partir del manifiesto, de modo que se pueden cambiar umbrales sin volver a correr YOLO.

Es reanudable: si se interrumpe, al volver a lanzarlo salta lo ya procesado.

Uso:  python 01_extraer.py            (--limite 200 para una prueba rapida)
"""
import argparse
import csv
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:            # permite importar las funciones de medida sin PyTorch (pruebas, aplicacion)
    torch = None
    Dataset = object

from ._comun import IMG_EXTS, cargar_config, leer_seleccion, phash64

CAMPOS = [
    "origen", "carpeta_raw", "clase", "archivo", "estado", "ancho", "alto",
    "conf", "n_aves", "x1", "y1", "x2", "y2", "area_ratio", "lado_recorte", "relleno",
    "nitidez", "brillo_p35", "brillo_media", "brillo_ave_p90", "brillo_ave_mediana", "contraste_ave", "phash_global", "phash_recorte",
    "ruta_completa", "ruta_recorte",
]


def leer_imagen(ruta):
    try:
        datos = np.fromfile(ruta, dtype=np.uint8)
        img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
        if img is None or img.shape[0] < 16 or img.shape[1] < 16:
            return None
        return img
    except Exception:
        return None


class Fotos(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i], leer_imagen(self.items[i]["origen"])


def recorte_cuadrado(img, caja, padding):
    """Recorte cuadrado centrado en la caja. Si el cuadrado se sale de la foto se desplaza hacia dentro;
    solo si es mas grande que la foto en un eje se rellena reflejando el borde. Nunca se estira el ave.
    Devuelve tambien el desplazamiento para pasar de coordenadas de la foto a coordenadas del recorte."""
    alto, ancho = img.shape[:2]
    x1, y1, x2, y2 = caja
    lado = max(8, int(round(max(x2 - x1, y2 - y1) * (1 + padding))))

    def rango(centro, largo):
        if lado >= largo:
            falta = lado - largo
            return 0, largo, falta // 2, falta - falta // 2
        a = int(round(centro - lado / 2))
        a = min(max(a, 0), largo - lado)
        return a, a + lado, 0, 0

    xa, xb, izq, der = rango((x1 + x2) / 2, ancho)
    ya, yb, arr, aba = rango((y1 + y2) / 2, alto)
    rec = img[ya:yb, xa:xb]
    relleno = izq + der + arr + aba
    if relleno:
        rec = cv2.copyMakeBorder(rec, arr, aba, izq, der, cv2.BORDER_REFLECT_101)
    return rec, lado, round(relleno / (2 * lado), 4), (xa - izq, ya - arr)


def reducir(img, lado_max):
    h, w = img.shape[:2]
    esc = lado_max / max(h, w)
    if esc >= 1:
        return img
    return cv2.resize(img, (max(1, int(round(w * esc))), max(1, int(round(h * esc)))), interpolation=cv2.INTER_AREA)


def guardar_jpg(ruta, img):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_name("." + ruta.name + ".part")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise IOError(f"No se pudo codificar {ruta}")
    buf.tofile(str(tmp))
    tmp.replace(ruta)


def procesar(item, img, det, cfg, data_out):
    """det: (cajas xyxy, confianzas) solo de la clase ave. Devuelve la fila del manifiesto."""
    fila = {k: "" for k in CAMPOS}
    fila.update({k: item[k] for k in ("origen", "carpeta_raw", "clase", "archivo")})
    if img is None:
        fila["estado"] = "corrupta"
        return fila

    alto, ancho = img.shape[:2]
    fila.update(estado="ok", ancho=ancho, alto=alto, phash_global=phash64(img), n_aves=0, conf=0.0)

    rel = Path(item["clase"]) / (item["nombre_salida"] + ".jpg")
    guardar_jpg(data_out / "completa" / rel, reducir(img, cfg["completa"]["lado_max"]))
    fila["ruta_completa"] = str(Path("completa") / rel)

    cajas, confs = det
    if len(confs):
        i = int(np.argmax(confs))                      # la deteccion de mayor confianza
        x1, y1, x2, y2 = [float(v) for v in cajas[i]]
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(ancho), x2), min(float(alto), y2)
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            rec, lado, relleno, (ox, oy) = recorte_cuadrado(img, (x1, y1, x2, y2), cfg["recorte"]["padding"])
            # Metricas sobre el recorte llevado SIEMPRE al mismo tamano, para que sean comparables
            lm = cfg["recorte"]["lado_metricas"]
            interp = cv2.INTER_AREA if lado >= lm else cv2.INTER_CUBIC
            gris = cv2.cvtColor(cv2.resize(rec, (lm, lm), interpolation=interp), cv2.COLOR_BGR2GRAY)
            # Brillo medido SOBRE EL AVE (la caja de deteccion), no sobre el fondo del recorte
            e = lm / lado
            bx1, by1 = int(max(0, (x1 - ox) * e)), int(max(0, (y1 - oy) * e))
            bx2, by2 = int(min(lm, (x2 - ox) * e)), int(min(lm, (y2 - oy) * e))
            ave = gris[by1:max(by2, by1 + 4), bx1:max(bx2, bx1 + 4)]
            fila.update(
                conf=round(float(confs[i]), 4),
                n_aves=int((confs >= cfg["filtros"]["conf_min"]).sum()),
                x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1),
                area_ratio=round((x2 - x1) * (y2 - y1) / (ancho * alto), 5),
                lado_recorte=lado, relleno=relleno,
                nitidez=round(float(cv2.Laplacian(gris, cv2.CV_64F).var()), 2),
                brillo_p35=round(float(np.percentile(gris, 35)), 1),
                brillo_media=round(float(gris.mean()), 1),
                brillo_ave_p90=round(float(np.percentile(ave, 90)), 1),
                brillo_ave_mediana=round(float(np.median(ave)), 1),
                contraste_ave=round(float(ave.std()), 1),
                phash_recorte=phash64(gris),
            )
            guardar_jpg(data_out / "recorte" / rel, reducir(rec, cfg["recorte"]["lado_max"]))
            fila["ruta_recorte"] = str(Path("recorte") / rel)
    return fila


def _identidad(lote):
    return lote


def leer_hechas(jsonl):
    hechas = set()
    if Path(jsonl).exists():
        with open(jsonl, encoding="utf-8") as f:
            for linea in f:
                try:
                    hechas.add(json.loads(linea)["origen"])
                except Exception:
                    pass
    return hechas


def listar_pendientes(cfg, seleccion, limite=0, hechas=()):
    """seleccion: lista de (carpeta dentro de raw_root, nombre final de la clase)."""
    raw = Path(cfg["raw_root"])
    clases_multi = {c for c in {cl for _, cl in seleccion} if sum(1 for _, x in seleccion if x == c) > 1}
    items = []
    for carpeta, clase in seleccion:
        d = raw / carpeta
        if not d.is_dir():
            print(f"AVISO: no existe {d}")
            continue
        fotos = sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
        if limite:
            fotos = fotos[:limite]
        prefijo = (carpeta.split()[0].lower() + "_") if clase in clases_multi else ""
        for f in fotos:
            if str(f) in hechas:
                continue
            items.append(dict(origen=str(f), carpeta_raw=carpeta, clase=clase, archivo=f.name,
                              nombre_salida=prefijo + f.stem))
    return items


def escribir_manifiesto_csv(res):
    """Manifiesto final en CSV (una fila por foto; si una foto aparece dos veces vale la ultima)."""
    res = Path(res)
    filas = {}
    with open(res / "manifiesto.jsonl", encoding="utf-8") as f:
        for linea in f:
            try:
                d = json.loads(linea)
                filas[d["origen"]] = d
            except Exception:
                pass
    with open(res / "manifiesto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS, extrasaction="ignore")
        w.writeheader()
        for k in sorted(filas):
            w.writerow(filas[k])
    return filas


def extraer(cfg, seleccion, limite=0, progreso=None, detener=None):
    """Detecta, recorta y mide. Lo usan este script y la aplicacion.
    progreso(hechas, total, img_por_segundo) se llama tras cada lote; si detener() devuelve True se para
    de forma limpia (lo ya procesado queda guardado y se puede reanudar). Devuelve las filas del manifiesto."""
    from ultralytics import YOLO

    data_out = Path(cfg["data_out"])
    res = Path(cfg["resultados"])
    res.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)
    jsonl = res / "manifiesto.jsonl"

    hechas = leer_hechas(jsonl)
    items = listar_pendientes(cfg, seleccion, limite, hechas)
    print(f"Ya procesadas: {len(hechas)} | pendientes: {len(items)}")

    if items:
        cuda = torch.cuda.is_available()
        modelo = YOLO(cfg["yolo"]["pesos"])
        y = cfg["yolo"]
        cargador = DataLoader(Fotos(items), batch_size=y["batch"], shuffle=False,
                              num_workers=y["workers"], collate_fn=_identidad)
        pool = ThreadPoolExecutor(max_workers=8)
        t0 = time.time()
        n = 0
        with open(jsonl, "a", encoding="utf-8") as salida:
            for lote in cargador:
                validas = [(it, im) for it, im in lote if im is not None]
                dets = {}
                if validas:
                    r = modelo.predict([im for _, im in validas], imgsz=y["imgsz"], conf=y["conf_deteccion"],
                                       classes=[y["clase_ave"]], max_det=10, half=cuda,
                                       device=0 if cuda else "cpu", verbose=False)
                    for (it, _), rr in zip(validas, r):
                        dets[it["origen"]] = (rr.boxes.xyxy.cpu().numpy(), rr.boxes.conf.cpu().numpy())
                vacio = (np.zeros((0, 4)), np.zeros((0,)))
                filas = list(pool.map(lambda p: procesar(p[0], p[1], dets.get(p[0]["origen"], vacio), cfg, data_out), lote))
                for fila in filas:
                    salida.write(json.dumps(fila, ensure_ascii=False) + "\n")
                salida.flush()
                n += len(lote)
                v = n / max(time.time() - t0, 1e-6)
                if progreso:
                    progreso(n, len(items), v)
                if n % (y["batch"] * 20) == 0 or n == len(items):
                    print(f"  {n}/{len(items)}  {v:.1f} img/s  faltan ~{(len(items) - n) / max(v, 1e-6) / 60:.1f} min", flush=True)
                if detener and detener():
                    break
        pool.shutdown()
        dur = time.time() - t0
        info = {
            "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
            "imagenes_esta_corrida": n, "segundos": round(dur, 1), "img_por_segundo": round(n / max(dur, 1e-6), 2),
            "gpu": torch.cuda.get_device_name(0) if cuda else "CPU", "cpu": platform.processor(),
            "torch": torch.__version__, "opencv": cv2.__version__,
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        }
        (res / "extraccion_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    return escribir_manifiesto_csv(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limite", type=int, default=0, help="procesar solo N imagenes por carpeta (prueba)")
    args = ap.parse_args()
    cfg = cargar_config(args.config)
    res = Path(cfg["resultados"])
    filas = extraer(cfg, leer_seleccion(cfg), limite=args.limite)
    n_ok = sum(1 for d in filas.values() if d["estado"] == "ok")
    n_rec = sum(1 for d in filas.values() if d.get("ruta_recorte"))
    print(f"\nManifiesto: {len(filas)} fotos | legibles: {n_ok} | con ave detectada: {n_rec}")
    print(f"  -> {res / 'manifiesto.csv'}")
    print("Siguiente paso:  python 02_filtrar_dividir.py")


if __name__ == "__main__":
    main()
