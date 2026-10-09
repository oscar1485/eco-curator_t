#!/usr/bin/env python3
"""Paso 0b: reconstruir y verificar las fotografias originales a partir de resultados/splits.csv.

Las fotografias pertenecen a sus autores y no se redistribuyen. Este script permite que otra persona:
  1. Descargue por la API publica de iNaturalist las 4.364 observaciones del estudio (inat_<N>.jpg).
  2. Obtenga la lista de enlaces de Macaulay Library (ml_<N>.jpg) para descargarlas manualmente.
  3. Verifique, con la huella perceptual (phash_global) y el SHA-256, que cada archivo es el mismo del estudio.

Uso (desde la carpeta del proyecto, con config.json apuntando a raw_root):
  python 00b_reconstruir_dataset.py                       inventario y verificacion de lo que ya esta en disco
  python 00b_reconstruir_dataset.py --descargar-inat      descarga las de iNaturalist que falten (verifica cada una)
  python 00b_reconstruir_dataset.py --descargar-inat --limite 50     prueba con 50
  python 00b_reconstruir_dataset.py --lista-macaulay      escribe resultados/macaulay_para_descargar.csv

Salidas en resultados/: reconstruir_dataset.log, inventario_raw.csv, reconstruccion_inat.csv, macaulay_para_descargar.csv
No modifica ni borra archivos existentes. Se puede interrumpir y relanzar.
"""
import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from comun import cargar_config, phash64

UA = "eco-curator-reconstruccion/1.0 (investigacion; oscar.diaz@campusucc.edu.co)"
UMBRAL_HASH = 6          # distancia de Hamming maxima para aceptar una foto descargada como la misma


class Registro:
    def __init__(self, ruta):
        self.archivo = open(ruta, "a", encoding="utf-8")
        self.pantalla = sys.stdout

    def write(self, t):
        self.pantalla.write(t); self.archivo.write(t); self.archivo.flush()

    def flush(self):
        self.pantalla.flush(); self.archivo.flush()


def hamming(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def hash_bytes(datos):
    import cv2
    img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else phash64(img)


def leer(url, reintentos=3, pausa=2.0):
    ultimo = None
    for i in range(reintentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            ultimo = e
            time.sleep(pausa * (i + 1))
    raise ultimo


def id_en_metadatos(datos):
    """Busca un identificador de Macaulay Library (ML<digitos> o .../asset/<digitos>) en los primeros 128 KB del archivo."""
    cab = datos[:131072].decode("latin-1", errors="ignore")
    m = re.search(r"macaulaylibrary\.org/asset/(\d{5,})", cab) or re.search(r"\bML[ _-]?(\d{5,})\b", cab)
    return m.group(1) if m else ""


def inventario(df, raw):
    filas = []
    for i, r in enumerate(df.itertuples(index=False), 1):
        ruta = raw / r.carpeta_raw / r.archivo
        f = {"archivo": r.archivo, "carpeta_raw": r.carpeta_raw, "existe": ruta.exists(), "sha256": "", "hamming_phash": "",
             "coincide": "", "id_en_metadatos": ""}
        if f["existe"]:
            datos = ruta.read_bytes()
            f["sha256"] = hashlib.sha256(datos).hexdigest()
            h = hash_bytes(datos)
            if h is not None and isinstance(r.phash_global, str):
                f["hamming_phash"] = hamming(h, r.phash_global)
                f["coincide"] = f["hamming_phash"] <= UMBRAL_HASH
            if not r.archivo.startswith(("inat_", "ml_")):
                f["id_en_metadatos"] = id_en_metadatos(datos)
        filas.append(f)
        if i % 1000 == 0:
            print(f"   inventario: {i}/{len(df)}", flush=True)
    return pd.DataFrame(filas)


def resumen(df, inv):
    t = df[["archivo", "carpeta_raw"]].merge(inv, on=["archivo", "carpeta_raw"])
    t["tipo"] = np.where(t.archivo.str.startswith("inat_"), "iNaturalist (inat_N)",
                         np.where(t.archivo.str.match(r"^ml_\d+\.jpg$"), "Macaulay con identificador (ml_N)", "Macaulay con numero secuencial"))
    print("\nResumen por tipo de archivo")
    for tipo, g in t.groupby("tipo"):
        print(f"  {tipo}: esperadas {len(g)} | en disco {int(g.existe.sum())} | coinciden con la huella {int((g.coincide == True).sum())}"
              + (f" | con identificador en los metadatos {int((g.id_en_metadatos != '').sum())}" if tipo.endswith("secuencial") else ""))
    return t


def descargar_inat(df, raw, inv, limite):
    ya = set(inv.loc[inv.coincide == True, "archivo"])
    pend = df[df.archivo.str.startswith("inat_") & ~df.archivo.isin(ya)]
    if limite:
        pend = pend.head(limite)
    print(f"\niNaturalist: {len(pend)} por descargar")
    ids = {int(re.search(r"inat_(\d+)", a).group(1)): (a, c, h) for a, c, h in zip(pend.archivo, pend.carpeta_raw, pend.phash_global)}
    claves = list(ids)
    filas = []
    for k in range(0, len(claves), 100):
        lote = claves[k:k + 100]
        url = "https://api.inaturalist.org/v1/observations?per_page=100&order_by=id&id=" + ",".join(map(str, lote))
        try:
            meta = json.loads(leer(url))
        except Exception as e:
            print(f"   fallo de la API en el lote {k}: {e}")
            continue
        time.sleep(1.2)
        por_id = {o["id"]: o for o in meta.get("results", [])}
        for oid in lote:
            archivo, carpeta, h_ref = ids[oid]
            o = por_id.get(oid)
            fila = {"archivo": archivo, "observacion": oid, "estado": "", "foto_id": "", "licencia": "", "autor": "", "hamming": ""}
            if not o or not o.get("photos"):
                fila["estado"] = "observacion_no_disponible"
                filas.append(fila); continue
            ok = False
            for foto in o["photos"]:
                u = foto["url"].replace("/square.", "/large.")
                try:
                    datos = leer(u)
                except Exception:
                    continue
                time.sleep(0.25)
                h = hash_bytes(datos)
                if h is None:
                    continue
                d = hamming(h, h_ref)
                if d <= UMBRAL_HASH:
                    destino = raw / carpeta / archivo
                    destino.parent.mkdir(parents=True, exist_ok=True)
                    tmp = destino.with_name("." + destino.name + ".part")
                    tmp.write_bytes(datos); tmp.replace(destino)
                    fila.update(estado="ok", foto_id=foto["id"], licencia=foto.get("license_code") or "todos los derechos reservados",
                                autor=(o.get("user") or {}).get("login", ""), hamming=d)
                    ok = True
                    break
                fila["hamming"] = d
            if not ok:
                fila["estado"] = fila["estado"] or "no_coincide_con_el_original"
            filas.append(fila)
        print(f"   {min(k + 100, len(claves))}/{len(claves)}", flush=True)
    r = pd.DataFrame(filas)
    if len(r):
        ruta = Path(cfg_res) / "reconstruccion_inat.csv"
        r.to_csv(ruta, index=False)
        print("\nResultado de la descarga:", r.estado.value_counts().to_dict(), f"\nDetalle y licencias en {ruta}")


def lista_macaulay(df, inv):
    t = df[["archivo", "carpeta_raw", "clase"]].merge(inv[["archivo", "carpeta_raw", "existe", "coincide", "id_en_metadatos"]],
                                                     on=["archivo", "carpeta_raw"])
    t = t[~t.archivo.str.startswith("inat_")].copy()
    def asset(r):
        m = re.match(r"^ml_(\d+)\.jpg$", r.archivo)
        return m.group(1) if m else (r.id_en_metadatos or "")
    t["asset_id"] = t.apply(asset, axis=1)
    t["url"] = np.where(t.asset_id != "", "https://macaulaylibrary.org/asset/" + t.asset_id, "")
    t["guardar_como"] = t.carpeta_raw + "/" + t.archivo
    t["estado"] = np.where(t.coincide == True, "ya_en_disco_y_verificada", np.where(t.asset_id != "", "descargar_manualmente", "sin_identificador"))
    ruta = Path(cfg_res) / "macaulay_para_descargar.csv"
    t[["guardar_como", "asset_id", "url", "estado", "clase"]].to_csv(ruta, index=False)
    print("\nMacaulay Library:", t.estado.value_counts().to_dict(), f"\nLista en {ruta}")
    print("Las fotografias de Macaulay Library no se descargan de forma automatica; abra cada enlace, guarde la imagen con el nombre indicado\n"
          "y vuelva a ejecutar este script para verificarlas.")


def main():
    global cfg_res
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--descargar-inat", action="store_true")
    ap.add_argument("--lista-macaulay", action="store_true")
    ap.add_argument("--limite", type=int, default=0)
    args = ap.parse_args()
    cfg = cargar_config(args.config)
    res = Path(cfg["resultados"]); cfg_res = str(res)
    raw = Path(cfg["raw_root"])
    sys.stdout = Registro(res / "reconstruir_dataset.log")
    print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} | {' '.join(sys.argv[1:]) or '(inventario)'} =====")
    df = pd.read_csv(res / "splits.csv", usecols=["carpeta_raw", "clase", "archivo", "phash_global"], dtype={"phash_global": str})
    print(f"Manifiesto: {len(df)} fotografias | carpeta de originales: {raw} ({'existe' if raw.exists() else 'NO existe'})")
    inv = inventario(df, raw)
    inv.to_csv(res / "inventario_raw.csv", index=False)
    resumen(df, inv)
    if args.descargar_inat:
        descargar_inat(df, raw, inv, args.limite)
        inv = inventario(df, raw); inv.to_csv(res / "inventario_raw.csv", index=False); resumen(df, inv)
    if args.lista_macaulay:
        lista_macaulay(df, inv)


if __name__ == "__main__":
    main()
