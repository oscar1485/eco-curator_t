#!/usr/bin/env python3
"""Paso 0b: descarga de iNaturalist las 4.651 fotografias de la lista, exactamente las mismas.

No busca "las mejores fotos" de cada especie: lee datos/imagenes.csv, que lista cada fotografia con su numero de
origen y su huella perceptual (pHash), y acepta una descarga solo si su huella coincide (distancia de Hamming <= 6).

El nombre de cada archivo conserva el numero de origen, que es de dos tipos (columna tipo_id del manifiesto):
  observacion  numero de observacion -> se consulta la API de iNaturalist y se prueba cada foto de la observacion
  foto         numero de foto        -> se descarga directamente la foto (servidor de datos abiertos o servidor estatico)
Si un numero no funciona con su tipo, se prueba el otro; la huella decide.

Guarda las fotos en originales/<carpeta>/<archivo>, y en resultados/descarga_inaturalist.csv la licencia,
el autor y la URL de cada una. Es reanudable: lo que ya esta en disco y coincide se salta.
Respeta los limites de iNaturalist: la API se consulta por lotes de 100, una consulta por segundo; las fotos se
descargan en paralelo (8 hilos por defecto). Si se interrumpe (Ctrl+C), guarda el registro y al relanzarlo continua.

Uso:
  python 00b_descargar_inaturalist.py                       todas
  python 00b_descargar_inaturalist.py --limite 20           prueba con 20 fotografias
  python 00b_descargar_inaturalist.py --especie "CRAX ALBERTI"
  python 00b_descargar_inaturalist.py --solo-planificar     cuenta lo que falta, sin descargar
  python 00b_descargar_inaturalist.py --hilos 12            mas descargas simultaneas (8 por defecto)
Licencias: las fotografias con «todos los derechos reservados» se pueden usar para investigar, pero no redistribuir.
"""
import argparse
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
from datetime import datetime

import pandas as pd

from comun_dataset import (UMBRAL_HASH, NoEncontrado, Registro, cargar_config, guardar_atomico, hamming, leer_manifiesto,
                        leer_url, phash_archivo, phash_bytes, ruta)

API = "https://api.inaturalist.org/v1/observations?per_page=100&id="
SERVIDORES = ("https://inaturalist-open-data.s3.amazonaws.com/photos/{id}/large.{ext}",
              "https://static.inaturalist.org/photos/{id}/large.{ext}")
EXTENSIONES = ("jpg", "jpeg", "png", "JPG")


class Descargador:
    def __init__(self, pausa_api, pausa_foto):
        self.pausa_api, self.pausa_foto = pausa_api, pausa_foto
        self.cache_obs = {}
        self.cerrojo_api = threading.Lock()      # la API se consulta de una en una (limite de iNaturalist), aunque haya varios hilos

    # ---------------------------------------------------------------- por numero de observacion
    def precargar_observaciones(self, ids):
        with self.cerrojo_api:
            self._precargar(ids)

    def _precargar(self, ids):
        faltan = [i for i in dict.fromkeys(ids) if i not in self.cache_obs]
        for k in range(0, len(faltan), 100):
            lote = faltan[k:k + 100]
            try:
                datos = json.loads(leer_url(API + ",".join(lote)))
            except Exception as e:
                print(f"   aviso: fallo la API en un lote de {len(lote)} observaciones ({e}); se reintentara foto a foto")
                continue
            finally:
                time.sleep(self.pausa_api)
            for o in datos.get("results", []):
                self.cache_obs[str(o["id"])] = o
            for i in lote:
                self.cache_obs.setdefault(i, None)

    def por_observacion(self, oid, h_ref):
        if oid not in self.cache_obs:
            self.precargar_observaciones([oid])
        o = self.cache_obs.get(oid)
        if not o:
            return None, {"detalle": "observacion no disponible"}
        mejor = {"detalle": "ninguna foto de la observacion coincide"}
        for foto in o.get("photos", []):
            url = (foto.get("url") or "").replace("/square.", "/large.")
            if not url:
                continue
            try:
                datos = leer_url(url)
            except Exception:
                continue
            finally:
                time.sleep(self.pausa_foto)
            h = phash_bytes(datos)
            if h is None:
                continue
            d = hamming(h, h_ref)
            info = {"hamming": d, "url_descarga": url, "foto_id": foto.get("id"), "observacion": o.get("id"),
                    "licencia": foto.get("license_code") or "todos los derechos reservados",
                    "atribucion": foto.get("attribution", ""), "autor": (o.get("user") or {}).get("login", "")}
            if d <= UMBRAL_HASH:
                return datos, info
            if "hamming" not in mejor or d < mejor["hamming"]:
                mejor = {**info, "detalle": "la foto mas parecida no coincide"}
        return None, mejor

    # ---------------------------------------------------------------- por numero de foto
    def por_foto(self, fid, h_ref):
        mejor = {"detalle": "foto no disponible"}
        for plantilla in SERVIDORES:
            for ext in EXTENSIONES:
                url = plantilla.format(id=fid, ext=ext)
                try:
                    datos = leer_url(url, reintentos=2)
                except NoEncontrado:
                    continue
                except Exception:
                    continue
                finally:
                    time.sleep(self.pausa_foto / 2)
                h = phash_bytes(datos)
                if h is None:
                    continue
                d = hamming(h, h_ref)
                info = {"hamming": d, "url_descarga": url, "foto_id": fid,
                        "licencia": "abierta (consultar la foto)" if "open-data" in url else "consultar la foto",
                        "atribucion": "", "autor": "", "observacion": ""}
                if d <= UMBRAL_HASH:
                    return datos, info
                mejor = {**info, "detalle": "la foto no coincide"}
                break                                   # el servidor respondio: no hace falta probar otras extensiones
        return None, mejor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--especie", default=None, help="nombre de la especie (mayusculas), p. ej. \"CRAX ALBERTI\"")
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--pausa-api", type=float, default=1.0)
    ap.add_argument("--pausa-foto", type=float, default=0.2, help="pausa de cada hilo entre descargas (s)")
    ap.add_argument("--hilos", type=int, default=8, help="descargas simultaneas (8 por defecto; no pasar de ~12)")
    ap.add_argument("--solo-planificar", action="store_true")
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    raw, res = ruta(cfg["raw_root"]), ruta(cfg["resultados"])
    res.mkdir(parents=True, exist_ok=True)
    sys.stdout = Registro(res / "descarga_inaturalist.log")
    print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} | {' '.join(sys.argv[1:])} =====")

    M = leer_manifiesto(cfg)
    M = M[M.fuente == "iNaturalist"]
    if args.especie:
        M = M[M.especie == args.especie.upper()]
    print(f"Lista: {len(M)} fotografias de iNaturalist | destino: {raw}")

    reg_csv = res / "descarga_inaturalist.csv"
    previo = pd.read_csv(reg_csv, dtype=str, keep_default_na=False) if reg_csv.exists() else pd.DataFrame()

    # 1. lo que ya esta en disco y coincide (si ya tiene registro de una descarga anterior, se conserva ese registro)
    con_registro = set(previo.loc[previo.estado == "ok", "archivo"]) if len(previo) else set()
    pend, filas, ya = [], [], 0
    for r in M.itertuples(index=False):
        destino = raw / r.carpeta_raw / r.archivo
        if destino.exists():
            h = phash_archivo(destino)
            if h and hamming(h, r.phash_global) <= UMBRAL_HASH:
                if r.archivo not in con_registro:
                    filas.append({"archivo": r.archivo, "carpeta_raw": r.carpeta_raw, "tipo_id": r.tipo_id, "estado": "ya_estaba",
                                  "hamming": hamming(h, r.phash_global)})
                ya += 1
                continue
        pend.append(r)
    print(f"Ya en disco y verificadas: {ya} | por descargar: {len(pend)}")
    if args.limite:
        pend = pend[:args.limite]
    if args.solo_planificar:
        t = pd.Series([p.tipo_id for p in pend]).value_counts().to_dict()
        print(f"Plan: {len(pend)} descargas {t}; tiempo estimado con {args.hilos} hilos ~{len(pend) * (args.pausa_foto + 0.6) / args.hilos / 60:.0f} min")
        return

    # 2. descarga en paralelo: la API se consulta antes, por lotes; las fotos se bajan con varios hilos
    d = Descargador(args.pausa_api, args.pausa_foto)
    obs_pend = [p.id_origen for p in pend if p.tipo_id == "observacion"]
    if obs_pend:
        print(f"Consultando la API para {len(obs_pend)} observaciones (lotes de 100, una consulta por segundo)...", flush=True)
    d.precargar_observaciones(obs_pend)

    def una(r):
        orden = (d.por_observacion, d.por_foto) if r.tipo_id == "observacion" else (d.por_foto, d.por_observacion)
        datos, info = orden[0](r.id_origen, r.phash_global)
        if datos is None:
            datos2, info2 = orden[1](r.id_origen, r.phash_global)
            if datos2 is not None:
                datos, info = datos2, {**info2, "detalle": "encontrada con el otro tipo de numero"}
        fila = {"archivo": r.archivo, "carpeta_raw": r.carpeta_raw, "tipo_id": r.tipo_id}
        if datos is not None:
            guardar_atomico(raw / r.carpeta_raw / r.archivo, datos)
            fila.update(info, estado="ok", sha256=hashlib.sha256(datos).hexdigest(), bytes=len(datos))
        else:
            fila.update(info, estado="no_disponible" if "no disponible" in info.get("detalle", "") else "no_coincide")
        return fila

    def guardar_registro():
        nuevo = pd.DataFrame(filas)
        if "hamming" in nuevo:
            nuevo["hamming"] = nuevo["hamming"].map(lambda v: "" if pd.isna(v) or v == "" else str(int(v)))
        nuevo = nuevo.astype(str).replace("nan", "")
        tabla = pd.concat([previo, nuevo]).drop_duplicates("archivo", keep="last") if len(previo) else nuevo
        tabla.to_csv(reg_csv, index=False, encoding="utf-8")
        return nuevo, tabla

    t0, hechas = time.time(), 0
    print(f"Descargando {len(pend)} fotografias con {args.hilos} hilos...", flush=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.hilos) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(una, r) for r in pend]):
                try:
                    filas.append(fut.result())
                except Exception as e:                       # un fallo inesperado no detiene las demas descargas
                    print(f"   error inesperado: {e}")
                hechas += 1
                if hechas % 100 == 0 or hechas == len(pend):
                    ok = sum(f["estado"] == "ok" for f in filas)
                    v = hechas / max(time.time() - t0, 1e-9) * 60
                    resta = (len(pend) - hechas) / max(v, 1e-9)
                    print(f"   {hechas}/{len(pend)} | descargadas {ok} | {v:.0f} por minuto | faltan ~{resta:.0f} min", flush=True)
                if hechas % 500 == 0:
                    guardar_registro()                       # si se interrumpe, no se pierde el registro
    except KeyboardInterrupt:
        print("\nInterrumpido: se guarda el registro de lo descargado; al volver a ejecutar se continua.")
        guardar_registro()
        raise SystemExit(1)

    # 3. registro (se combina con el de ejecuciones anteriores: queda el ultimo estado de cada archivo)
    nuevo, tabla = guardar_registro()
    print("\nResultado de esta ejecucion:", nuevo.estado.value_counts().to_dict() if len(nuevo) else "nada nuevo")

    # 4. resumen por especie, contando lo que hay verificado en disco segun el registro completo
    ok = set(tabla.loc[tabla.estado.isin(["ok", "ya_estaba"]), "archivo"])
    s = M.assign(en_disco=M.archivo.isin(ok)).groupby("especie").agg(esperadas=("archivo", "size"), verificadas=("en_disco", "sum"))
    s["faltan"] = s.esperadas - s.verificadas
    print("\n" + s.to_string())
    print(f"\nTotal iNaturalist: {int(s.verificadas.sum())} de {int(s.esperadas.sum())} verificadas | registro: {reg_csv}")
    if int(s.faltan.sum()):
        print("Las que faltan suelen ser observaciones o fotos que su autor borro o hizo privadas despues del estudio.")


if __name__ == "__main__":
    main()
