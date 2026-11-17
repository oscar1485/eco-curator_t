#!/usr/bin/env python3
"""Paso 22: analisis por especie (Tabla S12).

A partir de las predicciones guardadas (resultados/entrenamientos/*/predicciones_test_limpio.csv) calcula el F1 de
cada especie en el test limpio, lo promedia entre semillas y lo compara entre condiciones:
  - cambio de F1 por especie entre pares de condiciones y su correlacion de Spearman con la tasa de aceptacion
    del curador (resultados/splits.csv);
  - dispersion (desviacion estandar) del F1 entre especies en cada condicion y arquitectura;
  - diferencia de macro-F1 entre la mejor y la peor condicion, con todas las especies y sin las dos con menos fotos.
Salidas en <resultados>/revision/: por_especie_f1.csv, por_especie_vs_aceptacion.csv, por_especie_resumen.csv
Uso:  python 22_analisis_por_especie.py [--config config_articulo.json] [--semillas 0 1 2]
"""
import argparse, glob, math, sys
from pathlib import Path
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from comun import cargar_config

ARQ = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
COND = ["A_cruda_completa", "B_recorte", "C_curada", "D_control_aleatorio", "E_filtrada_completa"]
PARES = [("C_curada", "B_recorte"), ("C_curada", "D_control_aleatorio"), ("E_filtrada_completa", "A_cruda_completa"),
         ("B_recorte", "A_cruda_completa")]


def p_spearman(rho, n):
    """p bilateral de Spearman con la aproximacion t (n-2 gl)."""
    if abs(rho) >= 1: return 0.0
    t = abs(rho) * math.sqrt((n - 2) / (1 - rho * rho)); gl = n - 2
    try:
        from scipy.stats import t as T
        return float(2 * T.sf(t, gl))
    except ImportError:
        f = lambda x: math.gamma((gl + 1) / 2) / (math.sqrt(gl * math.pi) * math.gamma(gl / 2)) * (1 + x * x / gl) ** (-(gl + 1) / 2)
        N = 4000; h = t / N
        s = f(0) + f(t) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, N))
        return max(0.0, 1 - 2 * s * h / 3)


def f1_por_clase(path):
    p = pd.read_csv(path, usecols=["real", "predicha"])
    out = {}
    for c in sorted(p.real.unique()):
        tp = ((p.real == c) & (p.predicha == c)).sum(); fp = ((p.real != c) & (p.predicha == c)).sum()
        fn = ((p.real == c) & (p.predicha != c)).sum()
        out[c] = 100 * 2 * tp / (2 * tp + fp + fn)
    return pd.Series(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    ap.add_argument("--semillas", type=int, nargs="*", default=None, help="por defecto, todas las disponibles")
    a = ap.parse_args(); cfg = cargar_config(a.config); res = Path(cfg["resultados"])
    s = pd.read_csv(res / "splits.csv", usecols=["clase", "curada", "particion"], low_memory=False)
    acept = s.groupby("clase")["curada"].mean() * 100
    n_test = s[(s.particion == "test") & s.curada].groupby("clase").size()
    F, filas = {}, []
    for arq in ARQ:
        for c in COND:
            runs = sorted(glob.glob(str(res / "entrenamientos" / f"{c}__{arq}__s*" / "predicciones_test_limpio.csv")))
            if a.semillas is not None:
                runs = [r for r in runs if int(Path(r).parent.name.rsplit("__s", 1)[1]) in a.semillas]
            por = pd.concat([f1_por_clase(r) for r in runs], axis=1)
            F[(arq, c)] = por.mean(axis=1)
            filas.append(dict(arquitectura=arq, condicion=c, semillas=len(runs), sd_entre_especies=F[(arq, c)].std(),
                              f1_min=F[(arq, c)].min(), especie_f1_min=F[(arq, c)].idxmin(), macro_f1=F[(arq, c)].mean()))
    resumen = pd.DataFrame(filas)
    corr = []
    for arq in ARQ:
        for x, y in PARES:
            d = (F[(arq, x)] - F[(arq, y)]).dropna(); ac = acept.reindex(d.index)
            rho = ac.rank().corr(d.rank())
            corr.append(dict(arquitectura=arq, comparacion=f"{x[0]}-{y[0]}", cambio_medio=d.mean(), rho=rho,
                             p=p_spearman(rho, len(d)), especies=len(d)))
    corr = pd.DataFrame(corr)
    pocas = s.groupby("clase").size().nsmallest(2).index  # las dos especies con menos fotografias
    dif = []
    for arq in ARQ:
        m_all = {c: F[(arq, c)].mean() for c in COND}
        m_sin = {c: F[(arq, c)].drop(pocas, errors="ignore").mean() for c in COND}
        dif.append(dict(arquitectura=arq, dif_macro_todas=max(m_all.values()) - min(m_all.values()),
                        dif_macro_sin_2=max(m_sin.values()) - min(m_sin.values()), excluidas=" y ".join(pocas)))
    tabla = pd.DataFrame({f"{arq}|{c}": F[(arq, c)] for arq in ARQ for c in COND})
    tabla.insert(0, "aceptacion_%", acept); tabla.insert(1, "n_test_limpio", n_test)
    out = res / "revision"; out.mkdir(parents=True, exist_ok=True)
    tabla.round(2).to_csv(out / "por_especie_f1.csv", encoding="utf-8")
    corr.round(3).to_csv(out / "por_especie_vs_aceptacion.csv", index=False, encoding="utf-8")
    resumen.merge(pd.DataFrame(dif), on="arquitectura").round(2).to_csv(out / "por_especie_resumen.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 200)
    print(corr.round(3).to_string()); print(resumen.round(2).to_string()); print(pd.DataFrame(dif).round(2).to_string())
    print("n test limpio (menores):", n_test.nsmallest(5).to_dict())


if __name__ == "__main__":
    main()
