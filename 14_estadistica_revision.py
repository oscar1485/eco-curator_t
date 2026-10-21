#!/usr/bin/env python3
"""Paso 14 (revision interna del estudio): estadistica a partir de las predicciones guardadas, sin reentrenar.

  1. macro-F1 con IC 95 % por remuestreo (bootstrap, 2.000 remuestreos de las imagenes de prueba), por arquitectura,
     condicion y test; diferencias pareadas entre condiciones con IC y p corregido por Holm (Tablas S2 y S3)
  2. McNemar exacto por arquitectura y semilla, con correccion de Holm (Tabla S4)
  3. efecto del criterio de luminancia por especie: percentil 35 de todo el recorte frente a percentil 90 en la caja (Tabla S1)
  4. aceptacion por fuente dentro de cada especie (Tabla S5)
  5. prueba entre fuentes: exactitud por especie con IC y diferencias pareadas entre condiciones (Tablas S6 y S7)
  6. exactitud con solo el fondo: prueba t de Welch entre semillas con correccion de Holm
  7. tiempos de entrenamiento
  8. control de area: exactitud con solo el fondo con la misma vista de evaluacion para todos los modelos (Welch y Holm)
Usa todas las semillas que tengan predicciones para las cinco condiciones de cada arquitectura (en el articulo:
semillas 0-9 de MobileNetV3-Large y 0-2 de EfficientNet-B0 y ConvNeXt-Tiny); la columna "semillas" lo indica.
Salidas en resultados/revision/.   Uso:  python 14_estadistica_revision.py"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_config, fuente_por_archivo
from scipy.stats import ttest_ind

R = Path(cargar_config()["resultados"])
OUT = R / "revision"; OUT.mkdir(exist_ok=True)
B = 2000
rng = np.random.default_rng(12345)
ARQ = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
COND = ["A_cruda_completa", "B_recorte", "C_curada", "D_control_aleatorio", "E_filtrada_completa"]
PARES = [("C_curada", "A_cruda_completa"), ("C_curada", "D_control_aleatorio"), ("B_recorte", "A_cruda_completa"),
         ("C_curada", "B_recorte"), ("E_filtrada_completa", "A_cruda_completa"), ("C_curada", "E_filtrada_completa")]


def holm(p):
    p = np.asarray(p, float); m = len(p); orden = np.argsort(p); aj = np.empty(m); acc = 0
    for r, i in enumerate(orden):
        acc = max(acc, (m - r) * p[i]); aj[i] = min(1.0, acc)
    return aj


def macro_f1_rapido(y, yp, k):
    """macro-F1 vectorizado para matrices de remuestreo: y, yp de forma (B, n) con enteros 0..k-1."""
    f = np.zeros(y.shape[0])
    for c in range(k):
        tp = ((yp == c) & (y == c)).sum(1); fp = ((yp == c) & (y != c)).sum(1); fn = ((yp != c) & (y == c)).sum(1)
        d = 2 * tp + fp + fn
        f += np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)
    return f / k


def semillas_completas(arq):
    """Semillas con predicciones guardadas para las cinco condiciones de la arquitectura."""
    por_cond = [{int(p.parent.name.rsplit("__s", 1)[1]) for p in (R / "entrenamientos").glob(f"{c}__{arq}__s*/predicciones_test_limpio.csv")
                 if p.parent.name.rsplit("__s", 1)[1].isdigit()} for c in COND]
    return sorted(set.intersection(*por_cond))


def cargar(ruta):
    d = pd.read_csv(ruta)
    d["clave"] = d["origen"].astype(str).str.split("/").str[-2:].str.join("/")
    return d.sort_values("clave").reset_index(drop=True)


# ======================================================================= 1. experimento principal
filas, mcn, difs = [], [], []
for test in ("test_limpio", "test_completo"):
    for arq in ARQ:
        SEM = semillas_completas(arq)
        pred = {}
        for cond in COND:
            for s in SEM:
                pred[(cond, s)] = cargar(R / "entrenamientos" / f"{cond}__{arq}__s{s}" / f"predicciones_{test}.csv")
        base = pred[(COND[0], 0)]
        clases = sorted(base["real"].unique()); cid = {c: i for i, c in enumerate(clases)}; k = len(clases)
        for v in pred.values():
            assert (v["clave"].values == base["clave"].values).all()
        y = base["real"].map(cid).to_numpy(); n = len(y)
        idx = rng.integers(0, n, size=(B, n))
        Y = y[idx]
        boot = {}
        for cond in COND:
            f_sem = [f1_score(y, pred[(cond, s)]["predicha"].map(cid), average="macro") * 100 for s in SEM]
            b = np.mean([macro_f1_rapido(Y, pred[(cond, s)]["predicha"].map(cid).to_numpy()[idx], k) for s in SEM], 0) * 100
            boot[cond] = b
            filas.append(dict(test=test, arq=arq, cond=cond, semillas=len(SEM), f1_media=np.mean(f_sem), f1_de=np.std(f_sem, ddof=1),
                              ic_inf=np.percentile(b, 2.5), ic_sup=np.percentile(b, 97.5), n=n))
        for a, c in PARES:
            d = boot[a] - boot[c]
            obs = np.mean([f1_score(y, pred[(a, s)]["predicha"].map(cid), average="macro") for s in SEM]) * 100 - \
                  np.mean([f1_score(y, pred[(c, s)]["predicha"].map(cid), average="macro") for s in SEM]) * 100
            difs.append(dict(test=test, arq=arq, par=f"{a[0]}-{c[0]}", semillas=len(SEM), dif=obs, ic_inf=np.percentile(d, 2.5),
                             ic_sup=np.percentile(d, 97.5), p_boot=min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
            for s in SEM:
                ok_a = (pred[(a, s)]["predicha"] == pred[(a, s)]["real"]).to_numpy()
                ok_c = (pred[(c, s)]["predicha"] == pred[(c, s)]["real"]).to_numpy()
                n01, n10 = int((ok_a & ~ok_c).sum()), int((~ok_a & ok_c).sum())
                p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                mcn.append(dict(test=test, arq=arq, par=f"{a[0]}-{c[0]}", semilla=s, solo_primera=n01, solo_segunda=n10, p=p))

T = pd.DataFrame(filas); T.to_csv(OUT / "f1_ic_bootstrap.csv", index=False)
D = pd.DataFrame(difs)
D["p_holm"] = np.nan
for test, g in D.groupby("test"):
    D.loc[g.index, "p_holm"] = holm(g["p_boot"])
D.to_csv(OUT / "diferencias_ic_bootstrap.csv", index=False)
M = pd.DataFrame(mcn)
M["p_holm"] = np.nan
for test, g in M.groupby("test"):
    M.loc[g.index, "p_holm"] = holm(g["p"])
M.to_csv(OUT / "mcnemar_holm.csv", index=False)

# ======================================================================= 2. sesgo del filtro de luminancia por especie
S = pd.read_csv(R / "splits.csv", low_memory=False)
S["fuente"] = fuente_por_archivo(S.archivo)   # plataforma segun datos/imagenes.csv, no por el nombre
ca = S[S.con_ave]
lum = ca.groupby("clase").agg(con_ave=("archivo", "size"), rechazo_p35=("oscura_criterio_p35", "sum"),
                                rechazo_p90=("oscura", "sum"), rescatadas=("rescatada_melanica", "sum"))
lum["rechazo_p35_%"] = 100 * lum.rechazo_p35 / lum.con_ave
lum["rechazo_p90_%"] = 100 * lum.rechazo_p90 / lum.con_ave
# composicion del conjunto curado con cada criterio: los grupos de duplicados no dependen de la calidad
base_ok = S.con_ave & ~S.area_pequena & ~S.borrosa
ok_nuevo = base_ok & ~S.oscura
ok_viejo = base_ok & ~S.oscura_criterio_p35
assert (ok_nuevo == S.calidad_ok).all()
cur_n = S[ok_nuevo].groupby("grupo_dup").clase.first().value_counts()
cur_v = S[ok_viejo].groupby("grupo_dup").clase.first().value_counts()
assert int(cur_n.sum()) == int(S.curada.sum())
lum["curadas_p90"] = cur_n; lum["curadas_p35"] = cur_v
lum = lum.fillna(0)
lum["perdidas_con_p35"] = lum.curadas_p90 - lum.curadas_p35
lum["perdidas_%"] = 100 * lum.perdidas_con_p35 / lum.curadas_p90
tot = S.groupby("clase").size()
lum["aceptacion_p90_%"] = 100 * lum.curadas_p90 / tot; lum["aceptacion_p35_%"] = 100 * lum.curadas_p35 / tot
lum["cuota_p90_%"] = 100 * lum.curadas_p90 / lum.curadas_p90.sum(); lum["cuota_p35_%"] = 100 * lum.curadas_p35 / lum.curadas_p35.sum()
lum.sort_values("rechazo_p35_%", ascending=False).round(2).to_csv(OUT / "luminancia_por_especie.csv")

# ======================================================================= 3. aceptacion por fuente dentro de la especie
ambas = S.groupby("clase").fuente.nunique(); ambas = ambas[ambas == 2].index
F = S[S.clase.isin(ambas)].groupby(["clase", "fuente"]).agg(n=("archivo", "size"), aceptadas=("curada", "sum"),
                                                            duplicado=("causa", lambda c: (c == "duplicado").sum()),
                                                            sin_ave=("causa", lambda c: (c == "sin_ave").sum()),
                                                            borrosa=("causa", lambda c: (c == "borrosa").sum()),
                                                            area=("causa", lambda c: (c == "area_pequena").sum()))
F["aceptacion_%"] = 100 * F.aceptadas / F.n
F.round(1).to_csv(OUT / "aceptacion_fuente_por_especie.csv")
# estandarizada: tasa de cada fuente con los mismos pesos de especie (poblacion total de las especies compartidas)
w = S[S.clase.isin(ambas)].groupby("clase").size(); w = w / w.sum()
tasa = F["aceptacion_%"].unstack()
glob = S.groupby("fuente").curada.mean() * 100
std = {f: float((tasa[f] * w).sum()) for f in tasa.columns}
json.dump({"global_%": glob.round(2).to_dict(), "especies_compartidas": list(ambas),
           "estandarizada_por_especie_%": {k: round(v, 2) for k, v in std.items()},
           "cruda_en_especies_compartidas_%": (S[S.clase.isin(ambas)].groupby("fuente").curada.mean() * 100).round(2).to_dict()},
          open(OUT / "aceptacion_fuente_resumen.json", "w"), indent=1, ensure_ascii=False)

# ======================================================================= 4. prueba entre fuentes: por especie e IC
PF = R / "prueba_fuentes"
corr = sorted(p.name for p in PF.iterdir() if p.is_dir())
pe, icf = [], []
for test in ("test_otra_fuente__todas", "test_misma_fuente__todas"):
    grupos = {}
    for c in corr:
        cond, arq, s = c.split("__")
        grupos.setdefault((cond, arq), []).append(cargar(PF / c / f"predicciones_{test}.csv"))
    for (cond, arq), lst in grupos.items():
        base = lst[0]; clases = sorted(base.real.unique()); cid = {c: i for i, c in enumerate(clases)}; k = len(clases)
        y = base.real.map(cid).to_numpy(); n = len(y); idx = rng.integers(0, n, size=(B, n))
        b = np.mean([macro_f1_rapido(y[idx], d.predicha.map(cid).to_numpy()[idx], k) for d in lst], 0) * 100
        f = [f1_score(y, d.predicha.map(cid), average="macro") * 100 for d in lst]
        icf.append(dict(test=test, cond=cond, arq=arq, semillas=len(lst), f1=np.mean(f), ic_inf=np.percentile(b, 2.5), ic_sup=np.percentile(b, 97.5), n=n))
        for cl in clases:
            m = base.real == cl
            acc = [float((d.predicha[m] == cl).mean() * 100) for d in lst]
            # IC bootstrap de la exactitud por especie (remuestreando imagenes de esa especie, media de semillas)
            ii = np.where(m)[0]; r = rng.integers(0, len(ii), size=(B, len(ii)))
            bb = np.mean([(d.predicha.to_numpy()[ii][r] == cl).mean(1) for d in lst], 0) * 100
            pe.append(dict(test=test, cond=cond, arq=arq, especie=cl, n=int(m.sum()), exactitud=np.mean(acc),
                           ic_inf=np.percentile(bb, 2.5), ic_sup=np.percentile(bb, 97.5)))
pd.DataFrame(pe).round(2).to_csv(OUT / "fuentes_por_especie.csv", index=False)
pd.DataFrame(icf).round(2).to_csv(OUT / "fuentes_f1_ic.csv", index=False)

# ======================================================================= 5. tiempos de entrenamiento
t = []
for c in sorted((R / "entrenamientos").iterdir()):
    m = json.load(open(c / "metricas.json"))
    t.append(dict(cond=m["condicion"], arq=m["modelo"], seed=m["seed"], minutos=m["minutos_entrenamiento"], mejor_epoca=m["mejor_epoca"], n_train=m["n_train"], pasos=m["pasos_por_epoca"]))
t = pd.DataFrame(t); t.to_csv(OUT / "tiempos.csv", index=False)
print(t.groupby(["arq", "cond"])[["minutos", "mejor_epoca"]].mean().round(1))

# ======================================================================= 6. prueba entre fuentes: diferencias pareadas
rows = []
for test in ("test_otra_fuente__todas", "test_misma_fuente__todas"):
    for arq in ARQ:
        d = {c: [cargar(p / f"predicciones_{test}.csv") for p in sorted(PF.glob(f"{c}__{arq}__s*"))] for c in ("completa", "recorte", "curada")}
        base = d["completa"][0]; cl = sorted(base.real.unique()); cid = {c: i for i, c in enumerate(cl)}
        y = base.real.map(cid).to_numpy(); n = len(y); idx = rng.integers(0, n, size=(B, n))
        bb = {c: np.mean([macro_f1_rapido(y[idx], x.predicha.map(cid).to_numpy()[idx], len(cl)) for x in L], 0) * 100 for c, L in d.items()}
        for a, b in (("recorte", "completa"), ("curada", "completa"), ("curada", "recorte")):
            df_ = bb[a] - bb[b]
            rows.append(dict(test=test, arq=arq, par=f"{a}-{b}", dif=float(np.mean(df_)), ic_inf=float(np.percentile(df_, 2.5)),
                             ic_sup=float(np.percentile(df_, 97.5)), p=min(1, 2 * min((df_ <= 0).mean(), (df_ >= 0).mean()))))
X = pd.DataFrame(rows); X["p_holm"] = np.nan
for t_, g in X.groupby("test"):
    X.loc[g.index, "p_holm"] = holm(g.p)
X.round(4).to_csv(OUT / "fuentes_diferencias_ic.csv", index=False)

# ======================================================================= 7. solo fondo: t de Welch entre semillas
rows = []
for a in ARQ:
    f = R / "explicabilidad" / f"enmascarado_por_corrida_{a}.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f); d = d[d.variante == "solo_fondo"]
    g = {c: d[d.condicion == c].accuracy.values for c in d.condicion.unique()}
    for x, y_ in [("A_cruda_completa", "C_curada"), ("A_cruda_completa", "B_recorte"), ("E_filtrada_completa", "C_curada"),
                  ("C_curada", "D_control_aleatorio"), ("C_curada", "B_recorte")]:
        tt = ttest_ind(g[x], g[y_], equal_var=False)
        rows.append(dict(arq=a, par=x[0] + "-" + y_[0], semillas=f"{len(g[x])}/{len(g[y_])}", media_1=g[x].mean(), media_2=g[y_].mean(),
                         dif=g[x].mean() - g[y_].mean(), p=tt.pvalue))
if rows:
    W = pd.DataFrame(rows); W["p_holm"] = holm(W.p)
    W.round(4).to_csv(OUT / "solo_fondo_pruebas.csv", index=False)

# ======================================================================= 8. control de area (13_control_area.py)
f = R / "explicabilidad" / "control_area_por_corrida.csv"
if f.exists():
    d = pd.read_csv(f); d = d[d.variante == "solo_fondo"]
    rows = []
    for a in ARQ:
        for vista in ("completa", "recorte"):
            x = d[(d.modelo == a) & (d.vista_evaluacion == vista)]
            if x.empty:
                continue
            g = {c: x[x.condicion == c].accuracy.values for c in x.condicion.unique()}
            for p1, p2 in [("A_cruda_completa", "C_curada"), ("A_cruda_completa", "B_recorte"), ("E_filtrada_completa", "C_curada"),
                           ("C_curada", "D_control_aleatorio"), ("C_curada", "B_recorte")]:
                tt = ttest_ind(g[p1], g[p2], equal_var=False)
                rows.append(dict(arq=a, vista_evaluacion=vista, par=p1[0] + "-" + p2[0], semillas=f"{len(g[p1])}/{len(g[p2])}",
                                 media_1=g[p1].mean(), media_2=g[p2].mean(), dif=g[p1].mean() - g[p2].mean(), p=tt.pvalue))
    if rows:
        V = pd.DataFrame(rows); V["p_holm"] = holm(V.p)
        V.round(4).to_csv(OUT / "control_area_pruebas.csv", index=False)
# ======================================================================= 9. escenarios de ave cortada por el recorte central
# Con la foto completa, la evaluacion lleva el lado menor a 256 px y toma el cuadrado central de 224 px (protocolo de
# ImageNet): se conserva una region cuadrada de 0,875 x el lado menor, centrada. Para cada imagen del test limpio se
# calcula la fraccion de la caja del ave (YOLOv8) que queda dentro de esa region, y la exactitud de cada modelo, con
# su propia vista, se separa por escenario. Fuente: predicciones por imagen de 13_control_area.py.
f = R / "explicabilidad" / "control_area_predicciones.csv.gz"
if f.exists():
    sp = pd.read_csv(R / "splits.csv")
    lado = 224 / 256 * np.minimum(sp.ancho, sp.alto)
    x0, y0 = (sp.ancho - lado) / 2, (sp.alto - lado) / 2
    ix = (np.minimum(sp.x2, x0 + lado) - np.maximum(sp.x1, x0)).clip(0)
    iy = (np.minimum(sp.y2, y0 + lado) - np.maximum(sp.y1, y0)).clip(0)
    sp["fraccion_visible"] = ix * iy / ((sp.x2 - sp.x1) * (sp.y2 - sp.y1))
    ESC = ["completa (>= 99 %)", "cortada levemente (75-99 %)", "cortada 25-50 % (50-75 % visible)", "mas de la mitad fuera (< 50 %)"]
    sp["escenario"] = pd.cut(sp.fraccion_visible, [-1, .5, .75, .99, 2], labels=ESC[::-1]).astype(str)
    pr = pd.read_csv(f).merge(sp[["archivo", "escenario", "fraccion_visible"]], on="archivo", how="left")
    propia = np.where(pr.condicion.isin(["A_cruda_completa", "E_filtrada_completa"]), "completa", "recorte")
    pr = pr[pr.vista_evaluacion == propia]
    for v in ("original", "solo_ave", "solo_fondo"):
        pr[v] = (pr[v] == pr.real) * 100.0
    por_sem = pr.groupby(["modelo", "condicion", "escenario", "seed"])[["original", "solo_ave", "solo_fondo"]].mean()
    E = por_sem.groupby(level=[0, 1, 2]).agg(["mean", "std"])
    E.columns = [f"{a}_{b}" for a, b in E.columns]
    E["semillas"] = por_sem.groupby(level=[0, 1, 2]).size()
    E["imagenes"] = pr[pr.seed == pr.seed.min()].groupby(["modelo", "condicion", "escenario"]).size()
    E = E.reset_index()
    E["escenario"] = pd.Categorical(E.escenario, ESC, ordered=True)
    E.sort_values(["modelo", "condicion", "escenario"]).round(2).to_csv(OUT / "escenarios_ave_cortada.csv", index=False)
    t = sp[(sp.particion == "test") & sp.curada]
    pd.DataFrame({"imagenes": t.escenario.value_counts().reindex(ESC),
                  "porcentaje": (100 * t.escenario.value_counts(normalize=True)).reindex(ESC).round(1)}).rename_axis("escenario").to_csv(
        OUT / "escenarios_distribucion.csv")
# ======================================================================= 10. cifras del texto que salen directamente de los datos
# Recortes completados reflejando el borde y su exactitud en el test limpio (Limitaciones), detecciones multiples entre
# las curadas (Limitaciones), imagenes sin deteccion y rango de aceptacion por especie (seccion 4.1).
con_ave = S[S.con_ave]
reflejados = set(con_ave.loc[con_ave.relleno > 0, "origen"])
filas = []
for p in sorted((R / "entrenamientos").glob("[BC]_*/predicciones_test_limpio.csv")):
    cond, arq, sem = p.parent.name.split("__")
    d = pd.read_csv(p)
    d["reflejo"] = d.origen.isin(reflejados)
    for r, g in d.groupby("reflejo"):
        filas.append({"condicion": cond, "arq": arq, "semilla": sem, "reflejo": bool(r),
                      "exactitud": 100 * (g.real == g.predicha).mean(), "imagenes": len(g)})
A = pd.DataFrame(filas).groupby(["condicion", "arq", "reflejo"]).exactitud.mean().unstack()
A.columns = ["sin_reflejo", "con_reflejo"]
A.round(2).to_csv(OUT / "reflejo_borde_exactitud.csv")
cur = S[S.curada]
acep = S.groupby("clase").curada.mean() * 100
json.dump({"recortes_con_reflejo_%": round(100 * (con_ave.relleno > 0).mean(), 2),
           "test_limpio_B_C_exactitud_con_reflejo_%_min_max": [round(A.con_reflejo.min(), 2), round(A.con_reflejo.max(), 2)],
           "test_limpio_B_C_exactitud_sin_reflejo_%_min_max": [round(A.sin_reflejo.min(), 2), round(A.sin_reflejo.max(), 2)],
           "curadas_con_varias_detecciones": int((cur.n_aves > 1).sum()),
           "curadas_con_varias_detecciones_y_confianza_menor_0.7": int(((cur.n_aves > 1) & (cur.conf < 0.7)).sum()),
           "sin_deteccion_%": round(100 * (~S.con_ave).mean(), 2),
           "aceptacion_por_especie_%_min_max": {acep.idxmin(): round(acep.min(), 1), acep.idxmax(): round(acep.max(), 1)}},
          open(OUT / "cifras_texto.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("listo:", OUT)
