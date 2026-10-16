#!/usr/bin/env python3
"""Paso 0: comprueba librerias, GPU, rutas y cuantas imagenes hay por especie seleccionada.
Uso:  python 00_verificar_entorno.py
"""
import importlib
import sys
from pathlib import Path

from comun import IMG_EXTS, cargar_config, leer_seleccion

cfg = cargar_config()
ok = True

print("== Librerias")
for mod in ("numpy", "pandas", "cv2", "torch", "torchvision", "ultralytics"):
    try:
        m = importlib.import_module(mod)
        print(f"  OK   {mod:12s} {getattr(m, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  FALTA {mod:12s} ({e.__class__.__name__})  ->  pip install {'opencv-python' if mod == 'cv2' else mod}")

print("\n== GPU")
try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  OK   {p.name}  {p.total_memory / 2**30:.1f} GB")
    else:
        print("  AVISO: PyTorch no ve la GPU. Todo funcionara, pero en CPU sera muy lento.")
except Exception:
    pass

print("\n== Rutas")
raw = Path(cfg["raw_root"])
print(f"  raw_root   {raw}  {'OK' if raw.is_dir() else 'NO EXISTE'}")
print(f"  seleccion  {cfg['seleccion_csv']}  {'OK' if Path(cfg['seleccion_csv']).is_file() else 'NO EXISTE'}")
print(f"  data_out   {cfg['data_out']}  (se crea al extraer)")
print(f"  resultados {cfg['resultados']}")
if not raw.is_dir() or not Path(cfg["seleccion_csv"]).is_file():
    sys.exit("\nFaltan las fotografias o la lista de especies: ejecute primero 00a_preparar_dataset.py y 00b-00d (ver README).")

print("\n== Especies seleccionadas")
total = 0
clases = {}
for carpeta, clase in leer_seleccion(cfg):
    d = raw / carpeta
    n = sum(1 for f in d.iterdir() if f.suffix.lower() in IMG_EXTS) if d.is_dir() else -1
    if n < 0:
        ok = False
    clases[clase] = clases.get(clase, 0) + max(n, 0)
    total += max(n, 0)
    print(f"  {n if n >= 0 else 'NO EXISTE':>9}  {carpeta}" + (f"  ->  {clase}" if carpeta != clase else ""))
print(f"\n  {total} imagenes en {len(clases)} clases")
print("\nTodo listo: sigue con  python 01_extraer.py" if ok else "\nHay cosas por corregir (ver arriba).")
