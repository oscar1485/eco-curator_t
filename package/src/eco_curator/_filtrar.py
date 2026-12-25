#!/usr/bin/env python3
"""Paso 2 (rapido, se puede repetir cambiando umbrales en config.json):
  1. aplica los filtros de calidad sobre las medidas del manifiesto,
  2. agrupa casi-duplicados por especie (busqueda exacta, determinista) y elige un representante por grupo,
  3. reparte train/val/test POR GRUPO de duplicados, de modo que ninguna rafaga quede a ambos lados,
  4. define las condiciones experimentales sobre esa misma particion (test comun para todas).

Salidas en resultados/: splits.csv, resumen_filtros.csv, resumen_condiciones.csv,
                        pares_duplicados.csv, diagnostico.json
Uso:  python 02_filtrar_dividir.py
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ._comun import CONDICIONES, TESTS, cargar_config, hamming_matriz, seleccionar, seleccionar_test, semilla_estable


def hex_a_u64(serie):
    return np.array([int(h, 16) for h in serie], dtype=np.uint64)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def raiz(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def unir(self, a, b):
        ra, rb = self.raiz(a), self.raiz(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def pares_cercanos(h, umbral, bloque=256):
    """Pares (i, j), i < j, con Hamming <= umbral; y distancia al vecino mas cercano de cada elemento."""
    n = len(h)
    pares = []
    vecino = np.full(n, 64, dtype=np.int16)
    for a in range(0, n, bloque):
        d = hamming_matriz(h[a:a + bloque], h).astype(np.int16)
        d[np.arange(d.shape[0]), np.arange(a, a + d.shape[0])] = 99      # ignorar la diagonal
        vecino[a:a + d.shape[0]] = d.min(axis=1)
        ii, jj = np.nonzero(d <= umbral)
        ii = ii + a
        m = ii < jj
        pares.extend(zip(ii[m].tolist(), jj[m].tolist()))
    return pares, vecino


def causa_fila(f):
    """Causa unica de cada foto, en orden de precedencia."""
    if not f["con_ave"]:
        return "sin_ave"
    if f["area_pequena"]:
        return "area_pequena"
    if f["borrosa"]:
        return "borrosa"
    if f["oscura"]:
        return "oscura"
    return "aceptada" if f["curada"] else "duplicado"


def cargar_manifiesto(res):
    """Lee resultados/manifiesto.csv. Devuelve (fotos legibles ordenadas, total de filas, filas corruptas)."""
    df = pd.read_csv(Path(res) / "manifiesto.csv", dtype={"phash_global": str, "phash_recorte": str})
    for c in ("phash_global", "phash_recorte", "ruta_completa", "ruta_recorte"):
        df[c] = df[c].fillna("")
    n_total = len(df)
    corruptas = df[df["estado"] != "ok"]
    df = df[df["estado"] == "ok"].sort_values(["clase", "origen"]).reset_index(drop=True)
    return df, n_total, corruptas


def aplicar_filtros(df, F):
    """1. Filtros de calidad (instantaneo). Anade las columnas con_ave, area_pequena, borrosa, oscura, calidad_ok."""
    # ------------------------------------------------------------------ 1. filtros de calidad
    conf = df["conf"].fillna(0.0)
    df["con_ave"] = (df["ruta_recorte"] != "") & (conf >= F["conf_min"])
    df["area_pequena"] = df["con_ave"] & (df["area_ratio"] < F["area_min"])
    df["borrosa"] = df["con_ave"] & (df["nitidez"] < F["nitidez_min"])
    umbral_brillo = np.where(conf >= F["conf_rescate"], F["brillo_min_rescate"], F["brillo_min"])
    # Subexpuesta = ni siquiera las zonas claras del ave (percentil 90 dentro de la caja) llegan al umbral.
    # Un ave negra bien expuesta conserva brillos (pico, ojo, reflejos del plumaje) y no cae aqui.
    df["oscura"] = df["con_ave"] & (df["brillo_ave_p90"] < umbral_brillo)
    df["rescatada_melanica"] = df["con_ave"] & (df["brillo_ave_p90"] < F["brillo_min"]) & ~df["oscura"]
    # Solo para comparar en el articulo: lo que habria rechazado el criterio anterior (percentil 35 de todo el recorte)
    df["oscura_criterio_p35"] = df["con_ave"] & (df["brillo_p35"] < np.where(conf >= F["conf_rescate"], 40.0, 60.0))
    df["calidad_ok"] = df["con_ave"] & ~df["area_pequena"] & ~df["borrosa"] & ~df["oscura"]
    return df


def agrupar_duplicados(df, F):
    """2. Casi-duplicados por clase, representante de cada grupo y causa final de cada foto."""
    # ------------------------------------------------------------------ 2. casi-duplicados por especie
    df["grupo_dup"] = ""
    df["grupo_particion"] = ""
    df["vecino_hamming"] = 64
    df["curada"] = False
    df["ref_duplicado"] = ""
    df["hamming_ref_global"] = -1
    df["hamming_ref_recorte"] = -1
    for clase, idx in df.groupby("clase").groups.items():
        idx = np.array(sorted(idx))
        sub = df.loc[idx]
        hg = hex_a_u64(sub["phash_global"])
        uf = UnionFind(len(idx))
        pares, vecino = pares_cercanos(hg, F["hamming_global"])
        for a, b in pares:
            uf.unir(a, b)
        pos_rec = np.nonzero(sub["con_ave"].to_numpy())[0]
        if len(pos_rec) > 1:
            hc = hex_a_u64(sub["phash_recorte"].iloc[pos_rec])
            pares_c, _ = pares_cercanos(hc, F["hamming_recorte"])
            for a, b in pares_c:
                uf.unir(int(pos_rec[a]), int(pos_rec[b]))
        # Grupos para PARTIR (umbral mas laxo): una falsa union aqui no cuesta nada, una rafaga partida si
        uf2 = UnionFind(len(idx))
        for a, b in pares_cercanos(hg, F.get("hamming_particion", F["hamming_global"]))[0]:
            uf2.unir(a, b)
        for a in range(len(idx)):
            uf2.unir(a, uf.raiz(a))
        df.loc[idx, "grupo_particion"] = [f"{clase}#{uf2.raiz(i):05d}" for i in range(len(idx))]
        raices = np.array([uf.raiz(i) for i in range(len(idx))])
        df.loc[idx, "grupo_dup"] = [f"{clase}#{r:05d}" for r in raices]
        df.loc[idx, "vecino_hamming"] = vecino

        # representante = la mas nitida de las que pasan los filtros
        for r in np.unique(raices):
            miembros = idx[raices == r]
            buenos = df.loc[miembros][df.loc[miembros, "calidad_ok"]]
            if buenos.empty:
                continue
            rep = buenos.sort_values(["nitidez", "origen"], ascending=[False, True]).index[0]
            df.loc[rep, "curada"] = True
            otros = [m for m in miembros if m != rep]
            if otros:
                g_rep = hex_a_u64([df.loc[rep, "phash_global"]])
                df.loc[otros, "ref_duplicado"] = df.loc[rep, "archivo"]
                df.loc[otros, "hamming_ref_global"] = hamming_matriz(hex_a_u64(df.loc[otros, "phash_global"]), g_rep)[:, 0]
                con_rec = [m for m in otros if df.loc[m, "con_ave"]]
                if con_rec:
                    c_rep = hex_a_u64([df.loc[rep, "phash_recorte"]])
                    df.loc[con_rec, "hamming_ref_recorte"] = hamming_matriz(
                        hex_a_u64(df.loc[con_rec, "phash_recorte"]), c_rep)[:, 0]

    df["causa"] = df.apply(causa_fila, axis=1)
    return df


def partir(df, S):
    """3 y 4. Particion train/val/test por grupo de duplicados y control aleatorio (condicion D)."""
    # ------------------------------------------------------------------ 3. particion por grupo
    df["particion"] = ""
    objetivos = {"train": S["train"], "val": S["val"], "test": S["test"]}
    for clase, sub in df.groupby("clase"):
        tam = sub.groupby("grupo_particion").size()
        cur = sub.groupby("grupo_particion")["curada"].sum()
        n_img, n_cur = len(sub), max(int(sub["curada"].sum()), 1)
        grupos = sorted(tam.index)
        random.Random(semilla_estable(S["seed"], clase)).shuffle(grupos)
        grupos.sort(key=lambda g: -tam[g])                      # estable: los grupos grandes primero
        cuenta = {p: 0 for p in objetivos}
        cuenta_cur = {p: 0 for p in objetivos}
        asign = {}
        for g in grupos:
            # se equilibra a la vez el total de fotos y el total de fotos curadas de cada particion
            p = max(objetivos, key=lambda q: (objetivos[q] - cuenta[q] / n_img) + (objetivos[q] - cuenta_cur[q] / n_cur))
            asign[g] = p
            cuenta[p] += tam[g]
            cuenta_cur[p] += cur[g]
        df.loc[sub.index, "particion"] = sub["grupo_particion"].map(asign)

    # ------------------------------------------------------------------ 4. control aleatorio (condicion D)
    df["control_D"] = False
    for (clase, part), sub in df[df["particion"].isin(["train", "val"])].groupby(["clase", "particion"]):
        n_c = int(sub["curada"].sum())
        candidatos = sorted(sub.index[sub["con_ave"]])
        elegidos = random.Random(semilla_estable(S["seed"], "D", clase, part)).sample(candidatos, min(n_c, len(candidatos)))
        df.loc[elegidos, "control_D"] = True
    return df


CAUSAS = ["sin_ave", "area_pequena", "borrosa", "oscura", "duplicado", "aceptada"]


def curar(df, cfg):
    """Pasos 1 a 4 sobre el manifiesto ya cargado. Es lo que usan tanto este script como la aplicacion."""
    df = aplicar_filtros(df, cfg["filtros"])
    df = agrupar_duplicados(df, cfg["filtros"])
    return partir(df, cfg["split"])


def escribir_salidas(df, cfg, n_total, corruptas):
    """Escribe splits.csv y los resumenes en resultados/. Devuelve (resumen_filtros, resumen_condiciones, diagnostico)."""
    F, S = cfg["filtros"], cfg["split"]
    res = Path(cfg["resultados"])
    # ------------------------------------------------------------------ salidas
    df.to_csv(res / "splits.csv", index=False)

    causas = CAUSAS
    rf = df.groupby("clase")["causa"].value_counts().unstack(fill_value=0).reindex(columns=causas, fill_value=0)
    rf.insert(0, "legibles", df.groupby("clase").size())
    rf["rescatadas_melanicas"] = df.groupby("clase")["rescatada_melanica"].sum()
    rf["grupos_dup"] = df.groupby("clase")["grupo_dup"].nunique()
    rf.loc["TOTAL"] = rf.sum()
    rf["tasa_aceptacion_%"] = (100 * rf["aceptada"] / rf["legibles"]).round(1)
    rf.to_csv(res / "resumen_filtros.csv")

    filas = []
    for clase, sub in df.groupby("clase"):
        fila = {"clase": clase}
        for cond in CONDICIONES:
            for part in ("train", "val"):
                fila[f"{cond}|{part}"] = len(seleccionar(sub, cond, part))
        for t in TESTS:
            fila[t] = len(seleccionar_test(sub, t))
        filas.append(fila)
    rc = pd.DataFrame(filas).set_index("clase")
    rc.loc["TOTAL"] = rc.sum()
    rc.to_csv(res / "resumen_condiciones.csv")

    dup = df[df["ref_duplicado"] != ""][["clase", "archivo", "ref_duplicado", "hamming_ref_global",
                                          "hamming_ref_recorte", "grupo_dup", "ruta_recorte", "ruta_completa"]]
    dup.to_csv(res / "pares_duplicados.csv", index=False)

    ca = df[df["con_ave"]]
    tam_grupos = df.groupby("grupo_dup").size()
    tam_part = df.groupby("grupo_particion").size()
    diag = {
        "fotos_en_manifiesto": int(n_total), "corruptas": int(len(corruptas)), "legibles": int(len(df)),
        "umbrales": F, "split": S,
        "causas_total": {c: int((df["causa"] == c).sum()) for c in causas},
        "rescatadas_melanicas": int(df["rescatada_melanica"].sum()),
        "oscuras_segun_criterio_anterior_p35": int(df["oscura_criterio_p35"].sum()),
        "cuantiles_brillo_ave_p90": {str(q): round(float(ca["brillo_ave_p90"].quantile(q)), 1) for q in (0.01, 0.02, 0.05, 0.1, 0.25, 0.5)},
        "cuantiles_nitidez": {str(q): round(float(ca["nitidez"].quantile(q)), 1) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)},
        "cuantiles_brillo_p35": {str(q): round(float(ca["brillo_p35"].quantile(q)), 1) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)},
        "cuantiles_confianza": {str(q): round(float(ca["conf"].quantile(q)), 3) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)},
        "hamming_vecino_mas_cercano": {str(k): int(v) for k, v in df["vecino_hamming"].clip(upper=32).value_counts().sort_index().items()},
        "tamano_grupos": {"grupos": int(len(tam_grupos)), "de_1": int((tam_grupos == 1).sum()),
                          "de_2_a_5": int(((tam_grupos >= 2) & (tam_grupos <= 5)).sum()),
                          "mayores_de_5": int((tam_grupos > 5).sum()), "maximo": int(tam_grupos.max())},
        "grupos_de_particion": {"grupos": int(len(tam_part)), "maximo": int(tam_part.max()),
                                "mayores_de_10": int((tam_part > 10).sum())},
        "fuga_entre_particiones": int((df.groupby("grupo_particion")["particion"].nunique() > 1).sum()),
    }
    (res / "diagnostico.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")
    return rf, rc, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = cargar_config(args.config)
    res = Path(cfg["resultados"])
    df, n_total, corruptas = cargar_manifiesto(res)
    df = curar(df, cfg)
    rf, rc, diag = escribir_salidas(df, cfg, n_total, corruptas)

    pd.set_option("display.width", 200)
    print(rf.to_string())
    print()
    print(rc.loc[["TOTAL"]].T.to_string())
    pocas = rc.index[(rc["test_limpio"] < 10) & (rc.index != "TOTAL")].tolist()
    if pocas:
        print(f"\nAVISO: clases con menos de 10 imagenes en test_limpio: {pocas}")
    print(f"\nGrupos repartidos entre particiones (debe ser 0): {diag['fuga_entre_particiones']}")
    print(f"Archivos en {res}")
    print("Siguiente paso:  python 03_entrenar.py --condicion C_curada --modelo mobilenet_v3_large --seed 0 --prueba")


if __name__ == "__main__":
    main()
