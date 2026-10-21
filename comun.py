"""Utilidades compartidas por los scripts de la Fase 1 (Eco-Curator por linea de comandos)."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Condiciones experimentales: (filtro de imagenes, vista que ve el modelo)
#   vista "completa" = foto entera reducida; vista "recorte" = recorte cuadrado del ave (YOLO)
CONDICIONES = {
    "A_cruda_completa":    ("todas",    "completa"),  # linea base: todo, sin recorte ni filtros
    "B_recorte":           ("con_ave",  "recorte"),   # solo recorte YOLO, sin filtros de calidad
    "C_curada":            ("curada",   "recorte"),   # Eco-Curator completo
    "D_control_aleatorio": ("control",  "recorte"),   # submuestra aleatoria de B del tamano de C
    "E_filtrada_completa": ("curada",   "completa"),  # filtros sin recorte
}
TESTS = ("test_limpio", "test_completo")


def cargar_config(ruta=None):
    """config.json de esta carpeta, salvo que se indique otro (argumento --config o variable ECO_CONFIG)."""
    ruta = Path(ruta or os.environ.get("ECO_CONFIG") or AQUI / "config.json")
    if not ruta.is_absolute() and not ruta.exists():
        ruta = AQUI / ruta
    cfg = json.loads(ruta.read_text(encoding="utf-8"))
    cfg["_ruta"] = str(ruta.resolve())
    base = ruta.resolve().parent
    for clave in ("seleccion_csv", "resultados", "raw_root", "data_out", "pesos_principal", "pesos_fuentes"):
        if clave not in cfg:                                                    # pesos_*: opcionales
            continue
        p = Path(cfg[clave]).expanduser()                                       # relativas: respecto a config.json
        cfg[clave] = str(p if p.is_absolute() else (base / p).resolve())
    return cfg


def ruta_pesos(cfg, carpeta):
    """Carpeta de los pesos: "modelos" (experimento principal) o "modelos_fuentes" (prueba entre fuentes).
    Por defecto <data_out>/<carpeta>; config_articulo.json la apunta a los pesos publicados en modelos/."""
    clave = {"modelos": "pesos_principal", "modelos_fuentes": "pesos_fuentes"}[carpeta]
    return Path(cfg[clave]) if cfg.get(clave) else Path(cfg["data_out"]) / carpeta


def leer_seleccion(cfg):
    """Devuelve lista de (carpeta_raw, clase_final) de los grupos pedidos en config."""
    out = []
    with open(cfg["seleccion_csv"], encoding="utf-8-sig", newline="") as f:
        for fila in csv.DictReader(f):
            if fila["grupo"].strip() in cfg["grupos"]:
                out.append((fila["carpeta_raw"].strip(), fila["clase_final"].strip()))
    if not out:
        raise SystemExit(f"La seleccion no tiene especies de los grupos {cfg['grupos']}")
    return out


# --------------------------------------------------------------------------- hashing
def phash64(bgr_o_gris):
    """pHash de 64 bits (DCT 32x32 -> bloque 8x8 de bajas frecuencias, umbral = mediana).
    Mismo algoritmo que imagehash.phash; se devuelve como cadena hexadecimal de 16 caracteres."""
    import cv2
    g = bgr_o_gris
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    bajo = cv2.dct(g)[:8, :8]
    bits = (bajo > np.median(bajo)).flatten()
    valor = 0
    for b in bits:
        valor = (valor << 1) | int(b)
    return f"{valor:016x}"


def hamming_matriz(a, b):
    """Distancias de Hamming entre dos vectores uint64 -> matriz (len(a), len(b)) uint8."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    bytes_ = x.view(np.uint8).reshape(len(a), len(b), 8)
    return np.unpackbits(bytes_, axis=2).sum(axis=2).astype(np.uint8)


def semilla_estable(*partes):
    h = hashlib.md5("|".join(str(p) for p in partes).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


# --------------------------------------------------------------------------- seleccion por condicion
def seleccionar(df, condicion, particion):
    """Filas de splits.csv que usa una condicion en una particion ('train' o 'val')."""
    filtro, _ = CONDICIONES[condicion]
    d = df[df["particion"] == particion]
    if filtro == "todas":
        return d
    if filtro == "con_ave":
        return d[d["con_ave"]]
    if filtro == "curada":
        return d[d["curada"]]
    if filtro == "control":
        return d[d["control_D"]]
    raise ValueError(filtro)


def seleccionar_test(df, nombre_test):
    d = df[df["particion"] == "test"]
    if nombre_test == "test_limpio":
        return d[d["curada"]]
    if nombre_test == "test_completo":
        return d
    raise ValueError(nombre_test)


def ruta_vista(fila, vista, data_out):
    """Ruta de la imagen segun la vista. Si se pide recorte y no hubo deteccion, cae a la foto completa."""
    if vista == "recorte" and isinstance(fila["ruta_recorte"], str) and fila["ruta_recorte"]:
        return str(Path(data_out) / fila["ruta_recorte"])
    return str(Path(data_out) / fila["ruta_completa"])


LICENCIAS_PUBLICABLES = ("cc0", "cc-by")     # permiten republicar en un articulo CC BY (se excluyen NC, ND y SA)


def normalizar_licencia(texto):
    """'CC-BY', 'cc_by', ' cc-by ' -> 'cc-by'; 'todos los derechos reservados' y vacio -> ''."""
    t = str(texto if texto == texto and texto is not None else "").strip().lower().replace("_", "-").replace(" ", "-")
    return "" if (not t or "reservados" in t or "reserved" in t) else t


def fotografias_publicables(raiz=None, licencias=LICENCIAS_PUBLICABLES):
    """Filas de datos/imagenes.csv (indexadas por archivo_estudio, la clave de union con resultados/splits.csv) de las
    fotografias de iNaturalist cuya licencia permite publicarlas. Columnas: autor, licencia, atribucion, url_referencia."""
    import pandas as pd
    lista = pd.read_csv(Path(raiz or AQUI) / "datos" / "imagenes.csv")
    lista["licencia"] = lista["licencia"].map(normalizar_licencia)
    lista = lista[(lista["fuente"] == "iNaturalist") & lista["licencia"].isin(set(licencias))]
    return lista.set_index("archivo_estudio")[["autor", "licencia", "atribucion", "url_referencia"]]


def fuente_por_archivo(archivos, raiz=None):
    """Plataforma de cada fotografia ('iNaturalist' o 'Macaulay') segun datos/imagenes.csv (columna fuente, unida por
    archivo_estudio). No se deduce del nombre del archivo: algunas fotografias de iNaturalist no llevan el prefijo inat_."""
    import pandas as pd
    lista = pd.read_csv(Path(raiz or AQUI) / "datos" / "imagenes.csv", usecols=["archivo_estudio", "fuente"])
    mapa = lista.set_index("archivo_estudio")["fuente"].map(lambda f: "iNaturalist" if f == "iNaturalist" else "Macaulay")
    s = pd.Series(archivos).map(mapa)
    if s.isna().any():
        raise ValueError(f"{int(s.isna().sum())} archivos sin fila en datos/imagenes.csv, p. ej. {pd.Series(archivos)[s.isna()].iloc[0]}")
    return s.to_numpy()
