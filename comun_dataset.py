"""Funciones comunes de los pasos 00a-00d (obtener el dataset). Solo usa la biblioteca estandar, numpy, pandas y OpenCV."""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
UA = "eco-curator-dataset/3.0 (investigacion academica)"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
UMBRAL_HASH = 6          # distancia de Hamming maxima para aceptar que dos archivos son la misma fotografia


def ruta(p):
    """Rutas del config: absolutas tal cual; relativas, respecto a la carpeta del proyecto."""
    p = Path(p)
    return p if p.is_absolute() else RAIZ / p


def cargar_config(archivo=None):
    f = Path(archivo or os.environ.get("ECO_CONFIG") or RAIZ / "config.json")
    if not f.is_absolute() and not f.exists():
        f = RAIZ / f
    if not f.exists():
        sys.exit(f"No existe {f}. Ejecute primero: python 00a_preparar_dataset.py")
    return json.loads(f.read_text(encoding="utf-8"))


def leer_manifiesto(cfg):
    import pandas as pd
    f = ruta(cfg.get("manifiesto", "datos/imagenes.csv"))
    if not f.exists():
        sys.exit(f"No existe la lista de imagenes {f}")
    return pd.read_csv(f, dtype={"id_origen": str, "phash_global": str}, keep_default_na=False)


def phash64(img):
    """pHash de 64 bits identico al del estudio (comun.phash64): DCT de 32x32 en grises, bloque 8x8, umbral = mediana."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    bajo = cv2.dct(g)[:8, :8]
    bits = (bajo > np.median(bajo)).flatten()
    valor = 0
    for b in bits:
        valor = (valor << 1) | int(b)
    return f"{valor:016x}"


def phash_bytes(datos):
    import cv2
    img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else phash64(img)


def phash_archivo(p):
    try:
        return phash_bytes(Path(p).read_bytes())
    except OSError:
        return None


def hamming(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def hamming_matriz(a_hex, b_hex):
    """Distancias de Hamming entre dos listas de huellas (matriz len(a) x len(b))."""
    a = np.array([int(h, 16) for h in a_hex], dtype=np.uint64)[:, None]
    b = np.array([int(h, 16) for h in b_hex], dtype=np.uint64)[None, :]
    x = np.bitwise_xor(a, b)
    return np.unpackbits(x.view(np.uint8).reshape(x.shape + (8,)), axis=-1).sum(-1)


class NoEncontrado(Exception):
    pass


def leer_url(url, reintentos=4, pausa=2.0, timeout=60):
    """Descarga una URL. 404/403 -> NoEncontrado (no se reintenta). 429/5xx/red -> reintenta con espera creciente."""
    ultimo = None
    for i in range(reintentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                raise NoEncontrado(f"HTTP {e.code}")
            ultimo = e
            time.sleep(pausa * (2 ** i) * (5 if e.code == 429 else 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            ultimo = e
            time.sleep(pausa * (2 ** i))
    raise ultimo


class Registro:
    """Copia todo lo que se imprime a un archivo de registro."""

    def __init__(self, archivo):
        Path(archivo).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(archivo, "a", encoding="utf-8")
        self.pantalla = sys.stdout

    def write(self, t):
        self.pantalla.write(t)
        self.f.write(t)
        self.f.flush()

    def flush(self):
        self.pantalla.flush()
        self.f.flush()


def guardar_atomico(destino, datos):
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name("." + destino.name + ".part")
    tmp.write_bytes(datos)
    tmp.replace(destino)
