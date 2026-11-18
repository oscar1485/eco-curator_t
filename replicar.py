#!/usr/bin/env python3
"""Replica el estudio completo, en orden, con una sola orden (Windows, Linux, macOS o WSL).

Requisitos: las 13.353 fotografias en originales/ (pasos 00a-00d, ver README) y una GPU NVIDIA con PyTorch.
Los parametros son los del articulo (config.json). Las salidas van a replica/; los resultados publicados
(resultados/) no se tocan. Cada etapa es reanudable: si se interrumpe, al volver a lanzarlo se salta lo terminado.

Etapas (en este orden):
  dataset        comprueba que originales/ tiene exactamente las fotografias de datos/imagenes.csv (00d)
  entorno        librerias, GPU y rutas (00)
  extraer        deteccion del ave con YOLOv8m, recortes y medidas (01)                      ~5 min con GPU
  dividir        filtros, casi duplicados, particion 70/15/15 y listas por condicion (02, 08)   segundos
  entrenar       5 condiciones x 3 arquitecturas x 3 semillas + 7 semillas mas de MobileNetV3 (03)  ~12 h
  resumir        tabla de resultados (04)
  explicabilidad enmascarado y Grad-CAM: MobileNetV3 con 10 semillas, EfficientNet y ConvNeXt con 3 (06)
  control_area   cada modelo evaluado con foto completa y con recorte (13)
  fuentes        prueba entre fuentes: entrenar en Macaulay, probar en iNaturalist (10, 11, 12)  ~2 h
  estadistica    IC bootstrap, McNemar con Holm, prueba t de Welch, control de area, escenarios de ave cortada (14)
  tablas         tablas suplementarias S1-S12 (21, 22 y 17) en espanol e ingles, xlsx (17)
  figuras        graficas de las tres arquitecturas en espanol e ingles (07), figuras con fotografias de
                 ejemplo (09), panel Grad-CAM (18), diagramas del articulo (19)
                 y hojas de contacto internas (05)
  comparar       compara las cifras obtenidas con las publicadas (16)
Tiempos medidos en una RTX 4070 Laptop.

Uso:
  python replicar.py                       todo
  python replicar.py --prueba              comprobacion rapida (1 entrenamiento corto) antes de lanzar todo
  python replicar.py --desde entrenar      continua desde una etapa
  python replicar.py --solo comparar       una o varias etapas
  python replicar.py --parcial             sigue aunque falten fotografias (el resultado ya no es una replica exacta)
  python replicar.py --config otro.json    otra configuracion (por ejemplo, rutas absolutas en otro disco)
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

AQUI = Path(__file__).resolve().parent
MODELOS = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
CONDICIONES = ["A_cruda_completa", "B_recorte", "C_curada", "D_control_aleatorio", "E_filtrada_completa"]
ETAPAS = ["dataset", "entorno", "extraer", "dividir", "entrenar", "resumir", "explicabilidad", "control_area", "fuentes",
          "estadistica", "tablas", "figuras", "comparar"]


def ordenes(etapa):
    py = [sys.executable]
    if etapa == "dataset":
        return [py + ["00d_verificar_dataset.py"]]
    if etapa == "entorno":
        return [py + ["00_verificar_entorno.py"]]
    if etapa == "extraer":
        return [py + ["01_extraer.py"]]
    if etapa == "dividir":
        return [py + ["02_filtrar_dividir.py"], py + ["08_exportar_datasets.py"]]
    if etapa == "entrenar":
        # mismo orden que historial/correr_experimentos.sh: semillas 0-2 de las tres arquitecturas y luego 3-9 de MobileNetV3
        corridas = [(m, s) for m in MODELOS for s in (0, 1, 2)] + [("mobilenet_v3_large", s) for s in range(3, 10)]
        return [py + ["03_entrenar.py", "--condicion", c, "--modelo", m, "--seed", str(s)] for m, s in corridas for c in CONDICIONES]
    if etapa == "resumir":
        return [py + ["04_resumir.py"]]
    if etapa == "explicabilidad":
        return [py + ["06_explicabilidad.py", "--modelo", "mobilenet_v3_large", "--semillas"] + [str(s) for s in range(10)],
                py + ["06_explicabilidad.py", "--modelo", "efficientnet_b0", "--semillas", "0", "1", "2"],
                py + ["06_explicabilidad.py", "--modelo", "convnext_tiny", "--semillas", "0", "1", "2"]]
    if etapa == "control_area":
        return [py + ["13_control_area.py"]]
    if etapa == "fuentes":
        return [py + ["10_prueba_fuentes.py", "--modelos", "mobilenet_v3_large", "--semillas", "0", "1", "2", "3", "4"],
                py + ["10_prueba_fuentes.py", "--modelos", "efficientnet_b0", "convnext_tiny"],
                py + ["11_evaluar_con_recortes.py"],
                py + ["12_explicabilidad_fuentes.py"]]
    if etapa == "estadistica":
        return [py + ["14_estadistica_revision.py"]]
    if etapa == "tablas":
        return [py + ["21_sensibilidad_umbrales.py"], py + ["22_analisis_por_especie.py"], py + ["17_tablas_suplementarias.py"]]
    if etapa == "figuras":
        # figuras del articulo en los dos idiomas (las graficas 10, 11 y 13 son de MobileNetV3-Large); ejemplos con fotografias (09, consulta la licencia en
        # la API de iNaturalist) y hojas de contacto (05, uso interno, no se publican)
        return ([py + ["07_figuras.py", "--idioma", i] for i in ("es", "en")]
                + [py + ["09_figuras_ejemplos.py", "--idioma", i] for i in ("es", "en")]
                + [py + ["18_panel_gradcam.py", "--idioma", i] for i in ("es", "en")]
                + [py + ["19_figuras_articulo.py"]]
                + [py + ["20_tablas_articulo.py"]]
                + [py + ["05_hojas_contacto.py"]])
    if etapa == "comparar":
        return [py + ["16_comparar_con_articulo.py"]]
    raise ValueError(etapa)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desde", choices=ETAPAS)
    ap.add_argument("--solo", nargs="+", choices=ETAPAS)
    ap.add_argument("--prueba", action="store_true", help="dataset, entorno, extraer, dividir y un entrenamiento corto")
    ap.add_argument("--parcial", action="store_true", help="no detenerse si faltan fotografias")
    ap.add_argument("--config", default=None, help="config.json alternativo (se pasa a todos los pasos)")
    args = ap.parse_args()

    env = dict(os.environ)
    if args.config:
        env["ECO_CONFIG"] = str(Path(args.config).resolve())
    sys.path.insert(0, str(AQUI))
    from comun import cargar_config, ruta_pesos
    cfg = cargar_config(env.get("ECO_CONFIG"))
    res = Path(cfg["resultados"])
    if res.resolve() == (AQUI / "resultados").resolve() and not args.solo:
        sys.exit("La configuracion escribe en resultados/ (los resultados publicados). Use config.json (escribe en replica/).")
    res.mkdir(parents=True, exist_ok=True)
    log = open(res / "replicar.log", "a", encoding="utf-8")

    def decir(t):
        print(t, flush=True)
        log.write(t + "\n")
        log.flush()

    if args.solo:
        etapas = [e for e in ETAPAS if e in args.solo]
    elif args.desde:
        etapas = ETAPAS[ETAPAS.index(args.desde):]
    else:
        etapas = ETAPAS
    if args.prueba:
        etapas = ["dataset", "entorno", "extraer", "dividir", "prueba"]
    decir(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} | replicar.py {' '.join(sys.argv[1:])}")
    decir(f"Configuracion: {cfg['_ruta']} | resultados: {res} | imagenes procesadas y pesos: {cfg['data_out']}")

    for etapa in etapas:
        lista = ([[sys.executable, "03_entrenar.py", "--condicion", "C_curada", "--modelo", "mobilenet_v3_large",
                   "--seed", "0", "--prueba"]] if etapa == "prueba" else ordenes(etapa))
        decir(f"\n=== {datetime.now():%H:%M:%S} etapa {etapa} ({len(lista)} orden{'es' if len(lista) > 1 else ''})")
        t0 = time.time()
        for k, orden in enumerate(lista, 1):
            if len(lista) > 1:
                decir(f"--- [{k}/{len(lista)}] {' '.join(orden[1:])}")
            r = subprocess.run(orden, cwd=AQUI, env=env)
            if r.returncode != 0:
                if etapa == "dataset" and args.parcial:
                    decir("Faltan fotografias; se continua por --parcial (el resultado no es una replica exacta).")
                    continue
                if etapa == "dataset":
                    decir("\nFaltan fotografias o alguna no coincide (ver replica/resultados/verificacion_dataset.csv).\n"
                          "Obtengalas con 00b_descargar_inaturalist.py y 00c_macaulay.py (README), o use --parcial.")
                else:
                    decir(f"\nFALLO en la etapa {etapa}: {' '.join(orden[1:])} (codigo {r.returncode}).\n"
                          f"Corrija el problema y continue con: python replicar.py --desde {etapa}")
                sys.exit(1)
        if etapa == "prueba":          # el entrenamiento corto no debe mezclarse con los de la replica
            nombre = "C_curada__mobilenet_v3_large__s0__PRUEBA"
            shutil.rmtree(res / "entrenamientos" / nombre, ignore_errors=True)
            (ruta_pesos(cfg, "modelos") / f"{nombre}.pt").unlink(missing_ok=True)
        decir(f"=== etapa {etapa} terminada en {(time.time() - t0) / 60:.1f} min")
    decir(f"\nListo. Resultados en {res}" + ("" if args.prueba else f"; comparacion con el articulo: {res / 'comparacion_con_articulo.csv'}"))


if __name__ == "__main__":
    main()
