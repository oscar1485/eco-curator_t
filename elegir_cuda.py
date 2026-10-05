"""Decide que variante de PyTorch instalar, SIN descargar nada pesado.

1. Lee de nvidia-smi la version maxima de CUDA que admite el controlador instalado.
2. Entre las variantes que publica PyTorch (cu130, cu128, ...), toma la mas nueva que no supere esa version
   y que exista para esta version de Python y este sistema operativo.
Escribe en la salida estandar la variante elegida (p. ej. cu128) o "cpu". Los mensajes van por stderr.
"""
import os
import re
import subprocess
import sys
import urllib.request

CANDIDATAS = [130, 129, 128, 126, 124, 121, 118]      # 130 = CUDA 13.0, 128 = CUDA 12.8, ...
INDICE = "https://download.pytorch.org/whl/cu{}/torch/"


def cuda_del_controlador():
    """Version maxima de CUDA que admite el controlador NVIDIA, como entero (12.8 -> 128). None si no hay GPU."""
    try:
        salida = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", salida)
    return int(m.group(1)) * 10 + int(m.group(2)) if m else None


def hay_paquete(variante):
    """True si el indice de PyTorch tiene un paquete de esa variante para este Python y este sistema."""
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    plataforma = "win_amd64" if os.name == "nt" else r"linux\S*x86_64"
    try:
        with urllib.request.urlopen(INDICE.format(variante), timeout=30) as r:
            pagina = r.read().decode("utf-8", "ignore")
    except Exception:
        return False
    return re.search(rf"cu{variante}-{py}-{py}-\S*{plataforma}", pagina.replace("%2B", "+")) is not None


def elegir():
    maxima = cuda_del_controlador()
    if maxima is None:
        print("No se detecto una GPU NVIDIA con su controlador: se usara el procesador.", file=sys.stderr)
        return "cpu"
    print(f"El controlador NVIDIA admite hasta CUDA {maxima // 10}.{maxima % 10}.", file=sys.stderr)
    for v in CANDIDATAS:
        if v <= maxima and hay_paquete(v):
            print(f"Se instalara PyTorch para CUDA {v // 10}.{v % 10} (cu{v}).", file=sys.stderr)
            return f"cu{v}"
    print("No hay un PyTorch con GPU compatible con este controlador y esta version de Python: "
          "se usara el procesador. Actualizar el controlador NVIDIA suele resolverlo.", file=sys.stderr)
    return "cpu"


if __name__ == "__main__":
    print(elegir())
