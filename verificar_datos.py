#!/usr/bin/env python3
"""Verifica, paso por paso, que los datos necesarios estan en disco (y registra las versiones del entorno).

Uso:  python verificar_datos.py
Escribe resultados/verificacion_datos.json y verificacion_datos.log (se agrega al final).
No modifica nada.
"""
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import pandas as pd

from comun import cargar_config, ruta_pesos


def version(paquete):
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return "no instalado"


def contar_faltantes(rutas):
    falta = [r for r in rutas if not Path(r).exists()]
    return len(rutas) - len(falta), falta


def main():
    cfg = cargar_config(None)
    res = Path(cfg["resultados"])
    raw, out = Path(cfg["raw_root"]), Path(cfg["data_out"])
    log = open(res / "verificacion_datos.log", "a", encoding="utf-8")

    def decir(t=""):
        print(t); log.write(t + "\n"); log.flush()

    decir(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    entorno = {"python": platform.python_version(), "sistema": platform.platform()}
    for p in ("torch", "torchvision", "ultralytics", "opencv-python", "numpy", "pandas", "pillow", "scikit-learn"):
        entorno[p] = version(p)
    try:
        import torch
        entorno["cuda_disponible"] = torch.cuda.is_available()
        entorno["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    decir("Entorno: " + json.dumps(entorno, ensure_ascii=False))

    informe = {"entorno": entorno, "pasos": {}}
    splits_csv = res / "splits.csv"
    if not splits_csv.exists():
        decir("FALTA resultados/splits.csv: sin el no se puede verificar nada mas.")
        raise SystemExit(1)
    df = pd.read_csv(splits_csv)
    df["ruta_recorte"] = df["ruta_recorte"].fillna("")
    decir(f"Manifiesto: {len(df)} fotos, {df['clase'].nunique()} especies "
          f"({df['archivo'].str.startswith('inat_').sum()} iNaturalist, {(~df['archivo'].str.startswith('inat_')).sum()} Macaulay)")

    # Paso 01: fotos originales
    ok, falta = contar_faltantes([raw / c / a for c, a in zip(df["clase"], df["archivo"])] if raw.exists() else [])
    # las carpetas de origen pueden usar el nombre anterior de la especie: se prueba con 'carpeta_raw' si existe
    if "carpeta_raw" in df.columns and raw.exists():
        ok, falta = contar_faltantes([raw / c / a for c, a in zip(df["carpeta_raw"], df["archivo"])])
    informe["pasos"]["01_extraer (fotos originales)"] = {"ruta": str(raw), "esperadas": len(df), "presentes": ok, "faltan": len(df) - ok}
    # Pasos 03 y 10: imagenes procesadas
    comp, _ = contar_faltantes([out / r for r in df["ruta_completa"]])
    rec_df = df[df["ruta_recorte"] != ""]
    rec, _ = contar_faltantes([out / r for r in rec_df["ruta_recorte"]])
    informe["pasos"]["03/10 (fotos reducidas)"] = {"ruta": str(out), "esperadas": len(df), "presentes": comp, "faltan": len(df) - comp}
    informe["pasos"]["03/10 (recortes)"] = {"ruta": str(out), "esperadas": len(rec_df), "presentes": rec, "faltan": len(rec_df) - rec}
    # Pesos
    for nombre, carpeta, minimo in (("06/07/13 (pesos de las 80 corridas)", "modelos", 80),
                                    ("11/12 (pesos de la prueba entre fuentes)", "modelos_fuentes", 33)):
        c = ruta_pesos(cfg, carpeta)
        n = len(list(c.glob("*.pt"))) if c.exists() else 0
        informe["pasos"][nombre] = {"ruta": str(c), "esperadas": minimo, "presentes": n, "faltan": max(0, minimo - n)}
    # Resultados que se publican
    for nombre, ruta, esperado in (("04/07 (metricas de 45 corridas)", res / "entrenamientos", 45),
                                   ("10 (corridas entre fuentes)", res / "prueba_fuentes", 33)):
        n = len([p for p in ruta.glob("*/metricas.json")]) if ruta.exists() else 0
        informe["pasos"][nombre] = {"ruta": str(ruta), "esperadas": esperado, "presentes": n, "faltan": max(0, esperado - n)}

    requiere = {"01_extraer (fotos originales)": "01_extraer.py",
                "03/10 (fotos reducidas)": "03_entrenar.py, 05, 09, 10 (salen de 01_extraer.py)",
                "03/10 (recortes)": "03_entrenar.py, 10 (salen de 01_extraer.py)",
                "06/07 (pesos de las 45 corridas)": "06_explicabilidad.py (salen de 03_entrenar.py)",
                "11/12 (pesos de la prueba entre fuentes)": "11 y 12 (salen de 10_prueba_fuentes.py)",
                "04/07 (metricas de 45 corridas)": "04_resumir.py, 07_figuras.py",
                "10 (corridas entre fuentes)": "11 y 12"}
    decir("\nPaso | esperadas | presentes | faltan | necesario para")
    for k, v in informe["pasos"].items():
        marca = "OK " if v["faltan"] == 0 else "FALTA"
        decir(f"{marca} {k}: {v['presentes']}/{v['esperadas']} en {v['ruta']}  -> {requiere.get(k, '')}")
    (res / "verificacion_datos.json").write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    decir("\nGuardado en resultados/verificacion_datos.json")


if __name__ == "__main__":
    main()
