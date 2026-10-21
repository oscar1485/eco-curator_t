"""Funciones de la aplicacion Eco-Curator que NO dependen de la interfaz.
Toda la curacion se hace con las mismas funciones de 01_extraer.py y 02_filtrar_dividir.py;
aqui solo se prepara la configuracion, se listan carpetas y se exporta el resultado."""
import importlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from comun import AQUI, IMG_EXTS, ruta_vista

ext = importlib.import_module("01_extraer")
fil = importlib.import_module("02_filtrar_dividir")

# Clases del detector (COCO) que tienen sentido para fauna. El articulo se evaluo solo con "bird".
CLASES_DETECTOR = {"bird": 14, "cat": 15, "dog": 16, "horse": 17, "sheep": 18, "cow": 19,
                   "elephant": 20, "bear": 21, "zebra": 22, "giraffe": 23}
PESOS = ["yolov8m.pt", "yolov8s.pt", "yolov8n.pt"]      # el primero es el del articulo
PARTICIONES = ("train", "val", "test")


def config_base():
    return json.loads((AQUI / "config.json").read_text(encoding="utf-8"))


def hay_gpu():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def crear_config(entrada, salida, clase_detector=14, pesos="yolov8m.pt", filtros=None, split=None):
    """Configuracion de un proyecto: mismos valores por defecto que el articulo, con las rutas del usuario."""
    base = config_base()
    salida = Path(salida).expanduser()
    gpu = hay_gpu()
    cfg = {
        "raw_root": str(Path(entrada).expanduser()),
        "data_out": str(salida / "imagenes"),
        "resultados": str(salida / "resultados"),
        "yolo": dict(base["yolo"], pesos=pesos, clase_ave=int(clase_detector),
                     batch=base["yolo"]["batch"] if gpu else 4,
                     # dentro de la aplicacion las fotos se leen en el proceso principal: mas lento que el
                     # script, pero sin los problemas de los procesos auxiliares en Windows y en servidores
                     workers=0),
        "recorte": base["recorte"], "completa": base["completa"],
        "filtros": dict(base["filtros"], **(filtros or {})),
        "split": dict(base["split"], **(split or {})),
    }
    return cfg


def inventario(entrada):
    """Una fila por subcarpeta (clase) con su numero de imagenes."""
    entrada = Path(entrada).expanduser()
    filas = []
    try:
        carpetas = sorted(p for p in entrada.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:                       # no existe, no es carpeta o no hay permiso
        carpetas = []
    for d in carpetas:
        try:
            n = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS)
        except OSError:                   # carpetas protegidas del sistema (p. ej. "Mi musica" en Windows)
            continue
        if n:
            filas.append({"clase": d.name, "imagenes": n})
    return pd.DataFrame(filas, columns=["clase", "imagenes"])


def seleccion(entrada):
    return [(c, c) for c in inventario(entrada)["clase"]]


def estado_medicion(cfg, limite=0):
    """(imagenes ya medidas, imagenes pendientes)."""
    hechas = ext.leer_hechas(Path(cfg["resultados"]) / "manifiesto.jsonl")
    pendientes = ext.listar_pendientes(cfg, seleccion(cfg["raw_root"]), limite, hechas)
    return len(hechas), len(pendientes)


def medir(cfg, limite=0, progreso=None, detener=None):
    return ext.extraer(cfg, seleccion(cfg["raw_root"]), limite=limite, progreso=progreso, detener=detener)


def hay_manifiesto(cfg):
    return (Path(cfg["resultados"]) / "manifiesto.csv").exists()


def vista_previa(cfg):
    """Efecto de los filtros de calidad, sin duplicados (instantaneo). Devuelve el manifiesto con la columna
    'causa', donde 'aceptada' significa 'pasa los filtros de calidad' (aun puede resultar duplicada)."""
    df, n_total, corruptas = fil.cargar_manifiesto(cfg["resultados"])
    df = fil.aplicar_filtros(df, cfg["filtros"])
    df["causa"] = df.assign(curada=df["calidad_ok"]).apply(fil.causa_fila, axis=1) if len(df) else []
    return df, n_total, len(corruptas)


def curar(cfg):
    """Curacion completa: filtros, casi-duplicados y particion. Devuelve (df, n_total, corruptas)."""
    df, n_total, corruptas = fil.cargar_manifiesto(cfg["resultados"])
    return fil.curar(df, cfg), n_total, corruptas


def guardar(cfg, df, n_total, corruptas):
    """Escribe splits.csv, los resumenes y la configuracion usada en la carpeta de resultados."""
    rf, rc, diag = fil.escribir_salidas(df, cfg, n_total, corruptas)
    (Path(cfg["resultados"]) / "config_usada.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return rf, rc, diag


def resumen_por_clase(df):
    t = df.groupby("clase")["causa"].value_counts().unstack(fill_value=0).reindex(columns=fil.CAUSAS, fill_value=0)
    t.insert(0, "total", df.groupby("clase").size())
    t.loc["TOTAL"] = t.sum()
    t["aceptadas_%"] = (100 * t["aceptada"] / t["total"]).round(1)
    return t


def ejemplos(df, cfg, causa, n=12, semilla=0):
    """Hasta n fotos de una causa: lista de (ruta de la imagen, fila)."""
    d = df[df["causa"] == causa]
    if len(d) > n:
        d = d.sample(n, random_state=semilla)
    out = []
    for _, f in d.iterrows():
        ruta = ruta_vista(f, "recorte", cfg["data_out"])
        if Path(ruta).exists():
            out.append((ruta, f))
    return out


TAMANOS = [0, 384, 256, 224]      # 0 = tal como se guardaron en la medicion (lado mayor de hasta 512 px)


def exportar(df, cfg, destino, vista="recorte", progreso=None, lado=0):
    """Copia las fotos aceptadas a destino/<particion>/<clase>/. vista: 'recorte' (del sujeto) o 'completa'.
    lado: 0 copia el archivo tal cual (lado mayor de hasta 512 px); otro valor reduce la imagen para que su
    lado mayor mida eso (un recorte, que es cuadrado, queda de lado x lado). Nunca se amplia ni se deforma."""
    destino = Path(destino).expanduser()
    d = df[df["curada"]]
    cuenta = {p: 0 for p in PARTICIONES}
    for i, (_, f) in enumerate(d.iterrows(), 1):
        origen = Path(ruta_vista(f, vista, cfg["data_out"]))
        dst = destino / f["particion"] / f["clase"] / origen.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = ext.leer_imagen(str(origen)) if lado else None
        if img is not None and max(img.shape[:2]) > lado:
            ext.guardar_jpg(dst, ext.reducir(img, lado))
        else:
            shutil.copy2(origen, dst)
        cuenta[f["particion"]] += 1
        if progreso and (i % 50 == 0 or i == len(d)):
            progreso(i, len(d))
    df.to_csv(destino / "manifiesto_curacion.csv", index=False)
    usada = dict(cfg, exportacion={"vista": vista, "lado_max": lado or cfg[vista]["lado_max"]})
    (destino / "config_usada.json").write_text(json.dumps(usada, indent=2, ensure_ascii=False), encoding="utf-8")
    return cuenta


def comprimir(carpeta):
    carpeta = Path(carpeta)
    return shutil.make_archive(str(carpeta), "zip", root_dir=carpeta.parent, base_dir=carpeta.name)


def descomprimir(archivo_zip, destino):
    """Extrae un .zip subido por el usuario y devuelve la carpeta que contiene las subcarpetas de clases."""
    destino = Path(destino).resolve()
    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archivo_zip) as z:
        for m in z.infolist():
            objetivo = (destino / m.filename).resolve()
            if destino not in objetivo.parents and objetivo != destino:
                raise ValueError(f"Ruta no permitida dentro del zip: {m.filename}")
        z.extractall(destino)
    raiz = destino
    while True:          # si el zip trae una unica carpeta envolvente, se entra en ella
        sub = [p for p in raiz.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))]
        if len(sub) == 1 and len(inventario(raiz)) == 0:
            raiz = sub[0]
        else:
            return raiz


def subcarpetas(ruta):
    try:
        nombres = sorted(p.name for p in Path(ruta).iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []
    return [n for n in nombres if os.access(Path(ruta) / n, os.R_OK)]
