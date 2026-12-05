#!/usr/bin/env python3
"""Paso 28 (revision R1): costo y escalabilidad de la etapa de decision (filtros y casi-duplicados).

No necesita las imagenes ni la GPU: usa las medidas guardadas en resultados/manifiesto.csv y las funciones publicadas
de 02_filtrar_dividir.py.

1. Datos reales: tiempo de la etapa 2 completa (filtros + busqueda de casi-duplicados + grupos), mediana de varias
   repeticiones; pares comparados (dentro de cada especie, con la huella de la foto completa y la del recorte); pico de
   memoria (tracemalloc) y bytes por fila del manifiesto.
2. Escalabilidad de la busqueda exhaustiva de pares por especie con huellas sinteticas de 64 bits (n imagenes de una
   especie): tiempo y pico de memoria de la funcion publicada (pares_cercanos, que desempaqueta los bits) y de una
   variante con conteo de bits (numpy.bitwise_count), que da los mismos pares. Ajuste log(tiempo) = a + b log(n).
   En huellas aleatorias casi no hay pares cercanos: se mide el costo de comparar, que es el que crece con n.
3. Extrapolacion: tiempo de la etapa de medicion (lineal, 46,8 imagenes por segundo en la GPU del articulo, segun
   resultados/extraccion_info.json) y de la
   busqueda de pares para especies de 10.000, 100.000 y 1.000.000 de imagenes.

Los tiempos de 1 y 2 se midieron en el computador donde se corre este paso (se guarda su procesador); no en la
estacion de trabajo del articulo.
Salidas (resultados/revision/): escalabilidad_real.json, escalabilidad_sintetica.csv, escalabilidad_extrapolacion.csv
Uso:  python 28_escalabilidad.py [--tamanos 1000 2000 5000 10000 20000] [--repeticiones 5]
"""
import argparse
import copy
import importlib.util
import json
import platform
import subprocess
import time
import tracemalloc

import numpy as np
import pandas as pd

from comun import AQUI, cargar_config

spec = importlib.util.spec_from_file_location("filtrar", AQUI / "02_filtrar_dividir.py")
filtrar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(filtrar)

PUB = AQUI / "resultados"
OUT = PUB / "revision"
# etapa de medicion en el articulo (Seccion 4.1): velocidad guardada por 01_extraer.py
IMG_POR_SEGUNDO = float(json.loads((PUB / "extraccion_info.json").read_text(encoding="utf-8"))["img_por_segundo"])


def procesador():
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def pares_cercanos_popcount(h, umbral, bloque=256):
    """Igual que filtrar.pares_cercanos, pero cuenta los bits con numpy.bitwise_count (sin desempaquetar)."""
    n = len(h)
    pares = []
    vecino = np.full(n, 64, dtype=np.int16)
    for a in range(0, n, bloque):
        d = np.bitwise_count(np.bitwise_xor(h[a:a + bloque, None], h[None, :])).astype(np.int16)
        d[np.arange(d.shape[0]), np.arange(a, a + d.shape[0])] = 99
        vecino[a:a + d.shape[0]] = d.min(axis=1)
        ii, jj = np.nonzero(d <= umbral)
        ii = ii + a
        m = ii < jj
        pares.extend(zip(ii[m].tolist(), jj[m].tolist()))
    return pares, vecino


def medir(funcion, *args, repeticiones=1):
    """Mediana del tiempo (s) y pico de memoria (MB) asignada durante la llamada."""
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter(); funcion(*args); tiempos.append(time.perf_counter() - t0)
    tracemalloc.start(); funcion(*args); _, pico = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return float(np.median(tiempos)), pico / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(AQUI / "config_articulo.json"))
    ap.add_argument("--tamanos", type=int, nargs="+", default=[1000, 2000, 5000, 10000, 20000])
    ap.add_argument("--tamanos_popcount", type=int, nargs="+", default=[1000, 2000, 5000, 10000, 20000, 50000])
    ap.add_argument("--repeticiones", type=int, default=5)
    args = ap.parse_args()
    F = cargar_config(args.config)["filtros"]
    OUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. datos reales
    df0, n_total, corruptas = filtrar.cargar_manifiesto(PUB)
    por_especie = df0.groupby("clase").size()

    def etapa2():
        d = filtrar.aplicar_filtros(df0.copy(), copy.deepcopy(F))
        return filtrar.agrupar_duplicados(d, F)

    t_etapa2, mem_etapa2 = medir(etapa2, repeticiones=args.repeticiones)
    r = etapa2()
    con_rec = r[r.con_ave].groupby("clase").size()
    pares_global = int((por_especie * (por_especie - 1) // 2).sum())
    pares_recorte = int((con_rec * (con_rec - 1) // 2).sum())
    tamano = (PUB / "manifiesto.csv").stat().st_size
    real = {
        "procesador": procesador(), "numpy": np.__version__,
        "fotografias": int(n_total), "legibles": int(len(df0)), "especies": int(len(por_especie)),
        "fotografias_especie_max": int(por_especie.max()), "especie_max": por_especie.idxmax(),
        "pares_comparados_huella_global": pares_global, "pares_comparados_huella_recorte": pares_recorte,
        "pares_si_no_se_separara_por_especie": int(n_total * (n_total - 1) // 2),
        "curadas": int(r.curada.sum()),
        "etapa2_segundos_mediana": round(t_etapa2, 2), "etapa2_pico_memoria_MB": round(mem_etapa2, 1),
        "repeticiones": args.repeticiones,
        "manifiesto_bytes": int(tamano), "manifiesto_bytes_por_fila": round(tamano / n_total, 1),
        "huellas_bytes_por_imagen": 16,
        "etapa1_imagenes_por_segundo_articulo": round(IMG_POR_SEGUNDO, 2),
    }
    assert real["curadas"] == 10717, real["curadas"]
    (OUT / "escalabilidad_real.json").write_text(json.dumps(real, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(real, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------------ 2. sintetico
    rng = np.random.default_rng(2026)
    h_chk = rng.integers(0, 2 ** 63, size=3000, dtype=np.uint64) * 2 + rng.integers(0, 2, size=3000, dtype=np.uint64)
    h_chk[1::7] = h_chk[::7][:len(h_chk[1::7])] ^ np.uint64(0b1011)            # algunos casi-duplicados
    a, va = filtrar.pares_cercanos(h_chk, F["hamming_global"])
    b, vb = pares_cercanos_popcount(h_chk, F["hamming_global"])
    assert sorted(a) == sorted(b) and (va == vb).all()

    filas = []
    for impl, fn, tamanos in (("publicada (desempaqueta bits)", filtrar.pares_cercanos, args.tamanos),
                              ("conteo de bits (bitwise_count)", pares_cercanos_popcount, args.tamanos_popcount)):
        for n in tamanos:
            h = rng.integers(0, 2 ** 63, size=n, dtype=np.uint64) * 2 + rng.integers(0, 2, size=n, dtype=np.uint64)
            t, mem = medir(fn, h, F["hamming_global"], repeticiones=3 if n <= 10000 else 1)
            filas.append(dict(implementacion=impl, n=n, pares=n * (n - 1) // 2, segundos=t, pico_memoria_MB=mem,
                              ns_por_par=1e9 * t / (n * (n - 1) / 2)))
            print(f"{impl:32s} n={n:6d}  {t:8.2f} s  {mem:8.1f} MB")
    S = pd.DataFrame(filas)
    ajustes = {}
    for impl, g in S.groupby("implementacion"):
        g = g[g.n >= 2000]
        b, a = np.polyfit(np.log(g.n), np.log(g.segundos), 1)
        ajustes[impl] = (a, b)
        S.loc[S.implementacion == impl, "exponente"] = b
    S.to_csv(OUT / "escalabilidad_sintetica.csv", index=False, float_format="%.4g")

    # ------------------------------------------------------------------ 3. extrapolacion
    ext = []
    for n in (10_000, 100_000, 1_000_000):
        fila = dict(imagenes_de_una_especie=n, etapa1_horas=n / IMG_POR_SEGUNDO / 3600)
        for impl, (a, b) in ajustes.items():
            fila[f"pares_{impl}_horas"] = float(np.exp(a + b * np.log(n)) / 3600)
            fila[f"pares_{impl}_horas_cuadratico"] = float(S[(S.implementacion == impl)].iloc[-1].ns_por_par * n * (n - 1) / 2 / 1e9 / 3600)
        ext.append(fila)
    E = pd.DataFrame(ext)
    E.to_csv(OUT / "escalabilidad_extrapolacion.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S.round(4).to_string()); print(E.round(3).to_string())


if __name__ == "__main__":
    main()
