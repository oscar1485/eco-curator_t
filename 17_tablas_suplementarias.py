#!/usr/bin/env python3
"""Paso 17: tablas suplementarias S1-S12 del articulo, en espanol y en ingles (xlsx).

Lee las tablas que deja 14_estadistica_revision.py en <resultados>/revision/ y escribe en <resultados>/:
  Eco-Curator_Tablas_suplementarias_S1-S12.xlsx
  Eco-Curator_Supplementary_Tables_S1-S12.xlsx
No necesita las fotografias ni la GPU.

Uso:  python 17_tablas_suplementarias.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun import cargar_config  # noqa: E402

OUT = Path(cargar_config()["resultados"])
D = OUT / "revision"
sp = lambda s: s.capitalize()
F = "Arial"
# numero de especies presentes en las dos fuentes (paso 14), escrito con letras en los titulos de S5
_NUM = {"es": "cero una dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve".split(),
        "en": "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()}
_N_AMBAS = len(json.load(open(D / "aceptacion_fuente_resumen.json", encoding="utf-8"))["especies_compartidas"])
NA = {k: v[_N_AMBAS] for k, v in _NUM.items()}

T = {
"es": dict(
    arq={"mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"},
    cond={"A_cruda_completa": "A · cruda, foto completa", "B_recorte": "B · solo recorte", "C_curada": "C · curada",
          "D_control_aleatorio": "D · control aleatorio", "E_filtrada_completa": "E · filtrada, foto completa",
          "completa": "foto completa", "recorte": "recorte", "curada": "curada"},
    test={"test_limpio": "test limpio", "test_completo": "test completo", "test_otra_fuente__todas": "otra fuente (iNaturalist)",
          "test_misma_fuente__todas": "misma fuente (Macaulay Library)"},
    fuente={"Macaulay": "Macaulay Library", "iNaturalist": "iNaturalist"},
    archivo="Eco-Curator_Tablas_suplementarias_S1-S12.xlsx",
    leeme=["Eco-Curator: tablas suplementarias S1–S12",
           "Todas las cifras proceden de las predicciones guardadas de cada modelo y del manifiesto (resultados/splits.csv) y se reproducen con el script 14_estadistica_revision.py del repositorio (https://github.com/oscar1485/eco-curator_t).",
           "IC 95 %: intervalo de confianza por remuestreo (bootstrap) con 2.000 remuestreos de las imágenes de prueba (percentiles 2,5 y 97,5), promediando las semillas. p corregido: método de Holm-Bonferroni dentro de cada familia de pruebas (ver texto, sección 3.5).",
           "Valores en porcentaje salvo indicación."],
    S=[("S1", "Efecto del criterio de luminancia por especie: percentil 35 del brillo de todo el recorte (criterio antiguo) frente a percentil 90 dentro de la caja del ave (criterio actual). Ordenado por tasa de rechazo con el criterio antiguo."),
       ("S2", "Macro-F1 (%) con IC 95 % por remuestreo, por conjunto de prueba, arquitectura y condición (diez semillas en MobileNetV3-Large y tres en las demás)."),
       ("S3", "Diferencia de macro-F1 (puntos) entre pares de condiciones, con IC 95 % por remuestreo pareado, valor p del remuestreo y valor p corregido por Holm (18 comparaciones por conjunto de prueba)."),
       ("S4", "Prueba exacta de McNemar por arquitectura y semilla: imágenes que solo acierta la primera condición del par y que solo acierta la segunda, valor p y valor p corregido por Holm (96 pruebas por conjunto de prueba: diez semillas en MobileNetV3-Large y tres en las demás)."),
       ("S5", "Resultado del curador por fuente dentro de cada una de las " + NA["es"] + " especies presentes en las dos fuentes."),
       ("S6", "Prueba entre fuentes: exactitud (%) por especie, media de las semillas, con IC 95 % por remuestreo de las imágenes de esa especie."),
       ("S7", "Prueba entre fuentes: macro-F1 (%) con IC 95 % y diferencias entre condiciones con IC pareado y valor p corregido por Holm (9 comparaciones por conjunto de prueba)."),
       ("S8", "Exactitud con solo el fondo (test limpio): comparación entre condiciones con la prueba t de Welch entre semillas y valor p corregido por Holm (15 comparaciones).")
       , ("S9", "Control de área: exactitud con solo el fondo (test limpio) con la misma vista de evaluación para todos los modelos (fotografía completa o recorte), con la prueba t de Welch entre semillas y valor p corregido por Holm (30 comparaciones).")
       , ("S10", "Escenarios de ave cortada: exactitud (%) con la imagen original, con solo el ave y con solo el fondo en el test limpio, según la parte de la caja del ave que queda dentro del recorte central de 224 × 224 con que se evalúa la fotografía completa. Cada modelo se evalúa con su propia vista (A y E con la fotografía completa; B, C y D con el recorte). Media y desviación entre semillas. Primer bloque: número de imágenes de cada escenario.")
       , ("S11", "Sensibilidad de la curación a los umbrales: cada umbral se varía por separado (los demás como en el estudio) repitiendo filtros y agrupación de casi duplicados sobre las medidas guardadas, sin reentrenar. Aceptación global, especie con menor aceptación y mayor cambio por especie; segundo bloque: aceptación (%) por especie en cada ajuste.")
       , ("S12", "Análisis por especie: F1 (%) de cada especie en el test limpio, promedio entre semillas, por arquitectura y condición; correlación de Spearman entre el cambio de F1 y la tasa de aceptación; dispersión del F1 entre especies y diferencia de macro-F1 entre la mejor y la peor condición con todas las especies y sin las dos con menos fotografías.")],
    col=dict(especie="Especie", vista="Vista de evaluación", esc="Escenario (parte del ave dentro de la región evaluada)", orig="Original", sa="Solo ave", sf="Solo fondo", pct="Porcentaje", con_ave="Imágenes con ave", r35="Rechazadas, criterio antiguo", r35p="% rechazadas, criterio antiguo",
             r90="Bajo el umbral, criterio actual", r90p="% bajo el umbral, criterio actual", resc="Rescatadas por confianza",
             c90="Curadas, criterio actual", c35="Curadas, criterio antiguo", a90="Aceptación, criterio actual", a35="Aceptación, criterio antiguo",
             q90="Proporción en el conjunto curado, criterio actual", q35="Proporción en el conjunto curado, criterio antiguo",
             perd="Curadas perdidas con el criterio antiguo", perdp="% de curadas perdidas",
             test="Conjunto de prueba", arq="Arquitectura", cond="Condición", f1="Macro-F1, media", de="Desviación entre semillas",
             ici="IC 95 %, inferior", ics="IC 95 %, superior", n="Imágenes", par="Par (primera − segunda)", dif="Diferencia",
             p="p", ph="p corregido (Holm)", sem="Semilla", s1="Solo acierta la primera", s2="Solo acierta la segunda",
             fuente="Fuente", acept="Aceptadas", dup="Duplicadas", sin="Sin ave", bor="Desenfocadas", peq="Ave demasiado pequeña",
             ap="Aceptación", exa="Exactitud", sems="Semillas", m1="Media, primera", m2="Media, segunda", total="Total"),
    resumen="Resumen: aceptación global por fuente y aceptación con la misma composición por especies en las " + NA["es"] + " especies compartidas",
    glob="Global (todas las especies)", std="Misma composición por especies (" + str(_N_AMBAS) + " especies compartidas)", cruda="Sin ajustar (" + str(_N_AMBAS) + " especies compartidas)",
    bloque_f1="Macro-F1 con IC 95 %", bloque_dif="Diferencias entre condiciones",
),
"en": dict(
    arq={"mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"},
    cond={"A_cruda_completa": "A · raw, full photo", "B_recorte": "B · crop only", "C_curada": "C · curated",
          "D_control_aleatorio": "D · random control", "E_filtrada_completa": "E · filtered, full photo",
          "completa": "full photo", "recorte": "crop", "curada": "curated"},
    test={"test_limpio": "clean test", "test_completo": "full test", "test_otra_fuente__todas": "other source (iNaturalist)",
          "test_misma_fuente__todas": "same source (Macaulay Library)"},
    fuente={"Macaulay": "Macaulay Library", "iNaturalist": "iNaturalist"},
    archivo="Eco-Curator_Supplementary_Tables_S1-S12.xlsx",
    leeme=["Eco-Curator: Supplementary Tables S1–S12",
           "All figures come from the stored predictions of every model and from the manifest (resultados/splits.csv), and are reproduced with the script 14_estadistica_revision.py in the repository (https://github.com/oscar1485/eco-curator_t).",
           "95% CI: bootstrap confidence interval with 2,000 resamples of the test images (2.5th and 97.5th percentiles), averaging the seeds. Adjusted p: Holm–Bonferroni method within each family of tests (see main text, Section 3.5).",
           "Values in percent unless stated otherwise."],
    S=[("S1", "Effect of the luminance criterion per species: 35th percentile of the brightness of the whole crop (old criterion) versus 90th percentile inside the bird box (current criterion). Sorted by rejection rate under the old criterion."),
       ("S2", "Macro-F1 (%) with 95% bootstrap CI per test set, architecture and condition (ten seeds for MobileNetV3-Large, three for the others)."),
       ("S3", "Macro-F1 difference (points) between pairs of conditions, with 95% paired-bootstrap CI, bootstrap p-value and Holm-adjusted p-value (18 comparisons per test set)."),
       ("S4", "Exact McNemar test per architecture and seed: images correct only for the first condition of the pair and only for the second, p-value and Holm-adjusted p-value (96 tests per test set: ten seeds for MobileNetV3-Large, three for the others)."),
       ("S5", "Curator outcome per source within each of the " + NA["en"] + " species present in both sources."),
       ("S6", "Cross-source test: per-species accuracy (%), mean over seeds, with 95% bootstrap CI over the images of that species."),
       ("S7", "Cross-source test: macro-F1 (%) with 95% CI, and differences between conditions with paired CI and Holm-adjusted p-value (9 comparisons per test set)."),
       ("S8", "Background-only accuracy (clean test): comparison between conditions with Welch's t-test across seeds and Holm-adjusted p-value (15 comparisons).")
       , ("S9", "Area control: background-only accuracy (clean test) with the same evaluation view for every model (full photo or crop), with Welch's t-test across seeds and Holm-adjusted p-value (30 comparisons).")
       , ("S10", "Cut-bird scenarios: accuracy (%) on the original image, bird only and background only in the clean test, by how much of the bird box falls inside the 224 × 224 centre crop used to evaluate full photographs. Each model is evaluated with its own view (A and E with the full photo; B, C and D with the crop). Mean and SD across seeds. First block: number of images in each scenario.")
       , ("S11", "Sensitivity of the curation to the thresholds: each threshold is varied in turn (the others as in the study), repeating the filters and the near-duplicate grouping on the stored measurements, without retraining. Overall acceptance, species with the lowest acceptance and largest per-species change; second block: acceptance (%) per species for each setting.")
       , ("S12", "Per-species analysis: F1 (%) of each species on the clean test, averaged across seeds, per architecture and condition; Spearman correlation between the change in F1 and the acceptance rate; dispersion of F1 among species and difference in macro-F1 between the best and worst condition with all species and without the two with the fewest photographs.")],
    col=dict(especie="Species", con_ave="Images with a bird", r35="Rejected, old criterion", r35p="% rejected, old criterion",
             r90="Below threshold, current criterion", r90p="% below threshold, current criterion", resc="Rescued by confidence",
             c90="Curated, current criterion", c35="Curated, old criterion", a90="Acceptance, current criterion", a35="Acceptance, old criterion",
             q90="Share of curated set, current criterion", q35="Share of curated set, old criterion",
             perd="Curated images lost with old criterion", perdp="% of curated images lost",
             test="Test set", arq="Architecture", cond="Condition", f1="Macro-F1, mean", de="SD across seeds",
             ici="95% CI, lower", ics="95% CI, upper", n="Images", par="Pair (first − second)", dif="Difference",
             p="p", ph="Adjusted p (Holm)", sem="Seed", s1="Correct only for first", s2="Correct only for second",
             fuente="Source", acept="Accepted", dup="Duplicates", sin="No bird", bor="Blurry", peq="Bird too small",
             ap="Acceptance", exa="Accuracy", vista="Evaluation view", esc="Scenario (part of the bird inside the evaluated region)", orig="Original", sa="Bird only", sf="Background only", pct="Percent", sems="Seeds", m1="Mean, first", m2="Mean, second", total="Total"),
    resumen="Summary: overall acceptance per source and acceptance with the same species composition in the " + NA["en"] + " shared species",
    glob="Overall (all species)", std="Same species composition (" + str(_N_AMBAS) + " shared species)", cruda="Unadjusted (" + str(_N_AMBAS) + " shared species)",
    bloque_f1="Macro-F1 with 95% CI", bloque_dif="Differences between conditions",
),
}
PAR = {"C-A": ("C", "A"), "C-D": ("C", "D"), "B-A": ("B", "A"), "C-B": ("C", "B"), "E-A": ("E", "A"), "C-E": ("C", "E")}


def hoja(wb, nombre, titulo, bloques):
    ws = wb.create_sheet(nombre)
    ws["A1"] = f"Table {nombre}." if wb._lang == "en" else f"Tabla {nombre}."
    ws["A1"].font = Font(name=F, bold=True, size=11)
    ws["A2"] = titulo; ws["A2"].font = Font(name=F, size=10); ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    fila = 4; anchos = {}
    for sub, df in bloques:
        if sub:
            ws.cell(fila, 1, sub).font = Font(name=F, bold=True, size=10); fila += 1
        for j, c in enumerate(df.columns, 1):
            x = ws.cell(fila, j, c)
            x.font = Font(name=F, bold=True, size=9, color="FFFFFF"); x.fill = PatternFill("solid", fgColor="3F5B4B")
            x.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
            anchos[j] = max(anchos.get(j, 0), min(28, max(10, len(str(c)) * 0.55)))
        ws.row_dimensions[fila].height = 42
        fila += 1
        for r in df.itertuples(index=False):
            for j, v in enumerate(r, 1):
                x = ws.cell(fila, j, v)
                x.font = Font(name=F, size=9)
                x.border = Border(bottom=Side(style="hair", color="BBBBBB"))
                if isinstance(v, float):
                    x.number_format = "0.000" if df.columns[j - 1] in (T[wb._lang]["col"]["p"], T[wb._lang]["col"]["ph"]) else "0.00"
                    x.alignment = Alignment(horizontal="right")
                elif isinstance(v, (int,)):
                    x.alignment = Alignment(horizontal="right")
                anchos[j] = max(anchos.get(j, 0), min(34, len(str(v)) * 1.05 + 2))
            fila += 1
        fila += 1
    for j, a in anchos.items():
        ws.column_dimensions[get_column_letter(j)].width = a
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max(6, len(anchos)))
    ws.row_dimensions[2].height = 44
    ws.freeze_panes = "A4"


def construir(L):
    t = T[L]; c = t["col"]
    wb = Workbook(); wb._lang = L
    ws = wb.active; ws.title = "README" if L == "en" else "LEEME"
    for i, s in enumerate(t["leeme"], 1):
        ws.cell(i, 1, s).font = Font(name=F, bold=(i == 1), size=11 if i == 1 else 10)
        ws.cell(i, 1).alignment = Alignment(wrap_text=True, vertical="top")
    for k, (n, d) in enumerate(t["S"], len(t["leeme"]) + 2):
        ws.cell(k, 1, f"{'Table' if L == 'en' else 'Tabla'} {n}: {d}").font = Font(name=F, size=10)
        ws.cell(k, 1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 130

    # S1
    lum = pd.read_csv(D / "luminancia_por_especie.csv")
    s1 = pd.DataFrame({c["especie"]: lum.clase.map(sp), c["con_ave"]: lum.con_ave.astype(int),
                       c["r35"]: lum.rechazo_p35.astype(int), c["r35p"]: lum["rechazo_p35_%"],
                       c["r90"]: lum.rechazo_p90.astype(int), c["r90p"]: lum["rechazo_p90_%"], c["resc"]: lum.rescatadas.astype(int),
                       c["c90"]: lum.curadas_p90.astype(int), c["c35"]: lum.curadas_p35.astype(int),
                       c["a90"]: lum["aceptacion_p90_%"], c["a35"]: lum["aceptacion_p35_%"],
                       c["q90"]: lum["cuota_p90_%"], c["q35"]: lum["cuota_p35_%"],
                       c["perd"]: lum.perdidas_con_p35.astype(int), c["perdp"]: lum["perdidas_%"]})
    tot = {c["especie"]: c["total"], c["con_ave"]: int(lum.con_ave.sum()), c["r35"]: int(lum.rechazo_p35.sum()),
           c["r35p"]: round(100 * lum.rechazo_p35.sum() / lum.con_ave.sum(), 2), c["r90"]: int(lum.rechazo_p90.sum()),
           c["r90p"]: round(100 * lum.rechazo_p90.sum() / lum.con_ave.sum(), 2), c["resc"]: int(lum.rescatadas.sum()),
           c["c90"]: int(lum.curadas_p90.sum()), c["c35"]: int(lum.curadas_p35.sum()),
           c["a90"]: round(100 * lum.curadas_p90.sum() / 13353, 2), c["a35"]: round(100 * lum.curadas_p35.sum() / 13353, 2),
           c["q90"]: 100.0, c["q35"]: 100.0, c["perd"]: int(lum.perdidas_con_p35.sum()),
           c["perdp"]: round(100 * lum.perdidas_con_p35.sum() / lum.curadas_p90.sum(), 2)}
    s1 = pd.concat([s1, pd.DataFrame([tot])], ignore_index=True)
    hoja(wb, "S1", t["S"][0][1], [(None, s1)])

    # S2
    f = pd.read_csv(D / "f1_ic_bootstrap.csv")
    s2 = pd.DataFrame({c["test"]: f.test.map(t["test"]), c["arq"]: f.arq.map(t["arq"]), c["cond"]: f.cond.map(t["cond"]),
                       c["sems"]: f.semillas, c["f1"]: f.f1_media.round(2), c["de"]: f.f1_de.round(2), c["ici"]: f.ic_inf.round(2), c["ics"]: f.ic_sup.round(2), c["n"]: f.n})
    hoja(wb, "S2", t["S"][1][1], [(None, s2)])

    # S3
    d = pd.read_csv(D / "diferencias_ic_bootstrap.csv")
    s3 = pd.DataFrame({c["test"]: d.test.map(t["test"]), c["arq"]: d.arq.map(t["arq"]), c["par"]: d.par.map(lambda x: f"{PAR[x][0]} − {PAR[x][1]}"),
                       c["dif"]: d.dif.round(2), c["ici"]: d.ic_inf.round(2), c["ics"]: d.ic_sup.round(2), c["p"]: d.p_boot.round(3), c["ph"]: d.p_holm.round(3)})
    hoja(wb, "S3", t["S"][2][1], [(None, s3)])

    # S4
    m = pd.read_csv(D / "mcnemar_holm.csv")
    s4 = pd.DataFrame({c["test"]: m.test.map(t["test"]), c["arq"]: m.arq.map(t["arq"]), c["par"]: m.par.map(lambda x: f"{PAR[x][0]} − {PAR[x][1]}"),
                       c["sem"]: m.semilla, c["s1"]: m.solo_primera, c["s2"]: m.solo_segunda, c["p"]: m.p.round(4), c["ph"]: m.p_holm.round(4)})
    hoja(wb, "S4", t["S"][3][1], [(None, s4)])

    # S5
    a = pd.read_csv(D / "aceptacion_fuente_por_especie.csv")
    s5 = pd.DataFrame({c["especie"]: a.clase.map(sp), c["fuente"]: a.fuente.map(t["fuente"]), c["n"]: a.n, c["acept"]: a.aceptadas,
                       c["dup"]: a.duplicado, c["sin"]: a.sin_ave, c["bor"]: a.borrosa, c["peq"]: a.area, c["ap"]: a["aceptacion_%"]})
    r = json.load(open(D / "aceptacion_fuente_resumen.json"))
    res = pd.DataFrame([{c["fuente"]: t["fuente"][k], t["glob"]: r["global_%"][k], t["cruda"]: r["cruda_en_especies_compartidas_%"][k],
                         t["std"]: r["estandarizada_por_especie_%"][k]} for k in ("Macaulay", "iNaturalist")])
    hoja(wb, "S5", t["S"][4][1], [(None, s5), (t["resumen"], res)])

    # S6
    e = pd.read_csv(D / "fuentes_por_especie.csv")
    e = e.sort_values(["test", "especie", "arq", "cond"], ascending=[False, True, True, True])
    s6 = pd.DataFrame({c["test"]: e.test.map(t["test"]), c["especie"]: e.especie.map(sp), c["n"]: e.n, c["arq"]: e.arq.map(t["arq"]),
                       c["cond"]: e.cond.map(t["cond"]), c["exa"]: e.exactitud.round(2), c["ici"]: e.ic_inf.round(2), c["ics"]: e.ic_sup.round(2)})
    hoja(wb, "S6", t["S"][5][1], [(None, s6)])

    # S7
    g = pd.read_csv(D / "fuentes_f1_ic.csv").sort_values(["test", "arq", "cond"], ascending=[False, True, True])
    s7a = pd.DataFrame({c["test"]: g.test.map(t["test"]), c["arq"]: g.arq.map(t["arq"]), c["cond"]: g.cond.map(t["cond"]),
                        c["sems"]: g.semillas, c["f1"]: g.f1.round(2), c["ici"]: g.ic_inf.round(2), c["ics"]: g.ic_sup.round(2), c["n"]: g.n})
    h = pd.read_csv(D / "fuentes_diferencias_ic.csv").sort_values(["test", "arq"], ascending=[False, True])
    s7b = pd.DataFrame({c["test"]: h.test.map(t["test"]), c["arq"]: h.arq.map(t["arq"]),
                        c["par"]: h.par.map(lambda x: " − ".join(t["cond"][y] for y in x.split("-"))),
                        c["dif"]: h.dif.round(2), c["ici"]: h.ic_inf.round(2), c["ics"]: h.ic_sup.round(2), c["p"]: h.p.round(3), c["ph"]: h.p_holm.round(3)})
    hoja(wb, "S7", t["S"][6][1], [(t["bloque_f1"], s7a), (t["bloque_dif"], s7b)])

    # S8
    w = pd.read_csv(D / "solo_fondo_pruebas.csv")
    s8 = pd.DataFrame({c["arq"]: w.arq.map(t["arq"]), c["par"]: w.par.map(lambda x: f"{x[0]} − {x[2]}"), c["sems"]: w.semillas,
                       c["m1"]: w.media_1.round(2), c["m2"]: w.media_2.round(2), c["dif"]: w.dif.round(2), c["p"]: w.p.round(4), c["ph"]: w.p_holm.round(4)})
    hoja(wb, "S8", t["S"][7][1], [(None, s8)])
    if True:
        v = pd.read_csv(D / "control_area_pruebas.csv")
        s9 = pd.DataFrame({c["arq"]: v.arq.map(t["arq"]), c["vista"]: v.vista_evaluacion.map(t["cond"]), c["par"]: v.par.map(lambda x: f"{x[0]} − {x[2]}"),
                           c["sems"]: v.semillas, c["m1"]: v.media_1.round(2), c["m2"]: v.media_2.round(2), c["dif"]: v.dif.round(2), c["p"]: v.p.round(4), c["ph"]: v.p_holm.round(4)})
        hoja(wb, "S9", t["S"][8][1], [(None, s9)])
        ED = dict(zip(["completa (>= 99 %)", "cortada levemente (75-99 %)", "cortada 25-50 % (50-75 % visible)", "mas de la mitad fuera (< 50 %)"],
                      ["completa (≥ 99 %)", "cortada levemente (75–99 % visible)", "cortada entre 25 y 50 % (50–75 % visible)", "más de la mitad fuera (< 50 % visible)"]
                      if L == "es" else ["complete (≥ 99 %)", "slightly cut (75–99 % visible)", "25–50 % cut (50–75 % visible)", "more than half outside (< 50 % visible)"]))
        q = pd.read_csv(D / "escenarios_distribucion.csv")
        s10a = pd.DataFrame({c["esc"]: q.escenario.map(ED), c["n"]: q.imagenes, c["pct"]: q.porcentaje})
        e = pd.read_csv(D / "escenarios_ave_cortada.csv")
        orden = {k: i for i, k in enumerate(ED)}
        e = e.assign(_o=e.escenario.map(orden), _a=e.modelo.map({"mobilenet_v3_large": 0, "efficientnet_b0": 1, "convnext_tiny": 2})).sort_values(["_a", "condicion", "_o"])
        s10b = pd.DataFrame({c["arq"]: e.modelo.map(t["arq"]), c["cond"]: e.condicion.map(t["cond"]), c["esc"]: e.escenario.map(ED), c["n"]: e.imagenes, c["sems"]: e.semillas,
                             c["orig"]: e.original_mean.round(2), c["orig"] + (", DE" if L == "es" else ", SD"): e.original_std.round(2), c["sa"]: e.solo_ave_mean.round(2), c["sa"] + (", DE" if L == "es" else ", SD"): e.solo_ave_std.round(2),
                             c["sf"]: e.solo_fondo_mean.round(2), c["sf"] + (", DE" if L == "es" else ", SD"): e.solo_fondo_std.round(2)})
        hoja(wb, "S10", t["S"][9][1], [(None, s10a), (None, s10b)])
    # S11 y S12 (pasos 21 y 22)
    es = L == "es"
    u = pd.read_csv(D / "sensibilidad_umbrales.csv")
    s11a = pd.DataFrame({("Umbral" if es else "Threshold"): u.umbral.replace({"estudio": "estudio" if es else "study"}), ("Valor" if es else "Value"): u.valor,
                         ("Valor del estudio" if es else "Study value"): u.get("valor_estudio"),
                         ("Aceptación global (%)" if es else "Overall acceptance (%)"): u.aceptacion_global.round(2),
                         ("Especie con menor aceptación" if es else "Species with lowest acceptance"): u.especie_min.map(lambda x: sp(x) if isinstance(x, str) else x),
                         ("Menor aceptación (%)" if es else "Lowest acceptance (%)"): u.aceptacion_min.round(2),
                         ("Mayor cambio por especie (puntos)" if es else "Largest per-species change (points)"): u.max_cambio_especie.round(2),
                         ("Especie con mayor cambio" if es else "Species with largest change"): u.especie_max_cambio.map(lambda x: sp(x) if isinstance(x, str) else x),
                         ("Especies con cambio > 5 puntos" if es else "Species changing > 5 points"): u.especies_cambio_mayor_5})
    ue = pd.read_csv(D / "sensibilidad_umbrales_por_especie.csv").rename(columns={"clase": "Especie" if es else "Species"})
    ue.iloc[:, 0] = ue.iloc[:, 0].map(sp)
    hoja(wb, "S11", t["S"][10][1], [(None, s11a), (None, ue)])
    fe = pd.read_csv(D / "por_especie_f1.csv").rename(columns={"clase": "Especie" if es else "Species", "Unnamed: 0": "Especie" if es else "Species"})
    fe.iloc[:, 0] = fe.iloc[:, 0].map(sp)
    co = pd.read_csv(D / "por_especie_vs_aceptacion.csv")
    co["arquitectura"] = co.arquitectura.map(t["arq"])
    rs = pd.read_csv(D / "por_especie_resumen.csv")
    rs["arquitectura"] = rs.arquitectura.map(t["arq"]); rs["especie_f1_min"] = rs.especie_f1_min.map(sp)
    CL = {k: t["cond"].get(k[0], k) if False else k for k in []}
    letra = {"A_cruda_completa": "A", "B_recorte": "B", "C_curada": "C", "D_control_aleatorio": "D", "E_filtrada_completa": "E"}
    fe = fe.rename(columns=lambda x: (f"{t['arq'][x.split('|')[0]]} · {letra[x.split('|')[1]]}" if "|" in x else
                                      {"aceptacion_%": "Aceptación (%)" if es else "Acceptance (%)",
                                       "n_test_limpio": "Imágenes en el test limpio" if es else "Clean-test images"}.get(x, x)))
    co = co.rename(columns={"arquitectura": "Arquitectura" if es else "Architecture", "comparacion": "Comparación" if es else "Comparison",
                            "cambio_medio": "Cambio medio de F1 (puntos)" if es else "Mean change in F1 (points)", "rho": "Spearman ρ",
                            "p": "p", "especies": "Especies" if es else "Species"})
    rs["condicion"] = rs.condicion.map(letra)
    rs = rs.rename(columns={"arquitectura": "Arquitectura" if es else "Architecture", "condicion": "Condición" if es else "Condition",
                            "semillas": "Semillas" if es else "Seeds", "sd_entre_especies": "DE del F1 entre especies" if es else "SD of F1 among species",
                            "f1_min": "F1 mínimo (%)" if es else "Lowest F1 (%)", "especie_f1_min": "Especie con F1 mínimo" if es else "Species with lowest F1",
                            "macro_f1": "Macro-F1 (%)", "dif_macro_todas": "Mejor − peor condición, todas" if es else "Best − worst condition, all species",
                            "dif_macro_sin_2": "Mejor − peor condición, sin 2 especies" if es else "Best − worst condition, without 2 species",
                            "excluidas": "Especies excluidas" if es else "Excluded species"})
    hoja(wb, "S12", t["S"][11][1], [(None, fe), (None, co), (None, rs)])
    ruta = OUT / t["archivo"]; wb.save(ruta); print("escrito:", ruta)


for L in ("es", "en"):
    construir(L)
