import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager as fm
import sys
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from fuente import FAMILIA  # registra Inter con sus pesos (negrita incluida)
AZ, GRIS, ROJO, VERDE = "#1f4e79", "#f3f6fb", "#a93226", "#2e6b3a"

def caja(ax, x, y, w, h, texto, fc="white", ec=AZ, lw=2, fs=11, bold=False, color="#111"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w/2, y + h/2, texto, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.35)

def flecha(ax, x1, y1, x2, y2, color=AZ, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.8, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))

def nota(ax, x, y, texto, color=ROJO, fs=9.5, ha="center"):
    ax.text(x, y, texto, ha=ha, va="top", fontsize=fs, color=color, linespacing=1.35)

def fmt(n, es):
    """Separador de miles: punto en es; en en (norma MDPI) coma solo con cinco o mas cifras."""
    if es:
        return f"{n:,}".replace(",", ".")
    return f"{n:,}" if abs(n) >= 10000 else str(n)

def datos_curacion(res=None):
    """Cifras de la curacion leidas de resultados/splits.csv (una fila por fotografia, con la causa del rechazo y la particion)."""
    import os
    import pandas as pd
    if res is None:
        res = os.environ.get("ECO_RES", os.path.join(os.environ.get("ECO_REPO", "."), "resultados"))
    s = pd.read_csv(os.path.join(res, "splits.csv"), usecols=["causa", "particion", "curada"], low_memory=False)
    c = s["causa"].value_counts().to_dict()
    p = s.groupby("particion")["curada"].agg(["size", "sum"])
    D = {"total": len(s), "acep": int(c.get("aceptada", 0)), "dup": int(c.get("duplicado", 0)),
         "sin_ave": int(c.get("sin_ave", 0)), "area": int(c.get("area_pequena", 0)),
         "borr": int(c.get("borrosa", 0)), "oscu": int(c.get("oscura", 0))}
    for k in ("train", "val", "test"):
        D[k] = (int(p.loc[k, "size"]), int(p.loc[k, "sum"]))
    return D


def textos_curacion(es, D):
    n = lambda x: _n(x, es)
    tr, va, te = D["train"], D["val"], D["test"]
    rech = D["sin_ave"] + D["area"] + D["borr"] + D["oscu"]
    pct = f"{100 * D['acep'] / D['total']:.1f}".replace(".", "," if es else ".")
    if es:
        return dict(t1="CURACIÓN", t2="CONDICIONES DE ENTRENAMIENTO (misma partición 70/15/15)",
                    a=f"Fotografías\n{n(D['total'])}\n19 especies", b="Con ave\ndetectada y\nde calidad", c="Sin\nduplicados",
                    d=f"Conjunto curado\n{n(D['acep'])} ({pct} %)",
                    r1=f"rechaza {n(rech)}: sin ave {n(D['sin_ave'])}\npequeña {n(D['area'])} · borrosa {n(D['borr'])}\nsubexpuesta {n(D['oscu'])}",
                    r2=f"rechaza {n(D['dup'])}\nduplicadas",
                    todas=f"Todas las fotografías\nentren. {n(tr[0])} · valid. {n(va[0])} · prueba {n(te[0])}",
                    cur=f"Solo las curadas\nentren. {n(tr[1])} · valid. {n(va[1])} · prueba {n(te[1])}",
                    A="A · cruda", Av="foto completa", B="B · solo recorte", Bv="recorte del ave",
                    C="C · curada", Cv="recorte del ave", D="D · control aleatorio", Dv="recorte del ave",
                    E="E · filtrada", Ev="foto completa", ent="entren.", val="valid.",
                    tl=f"Test limpio: {n(te[1])} imágenes (las aceptadas) · Test completo: {n(te[0])} (todas las de prueba)",
                    tD="al azar entre las de B\n(mismo tamaño que C)")
    return dict(t1="CURATION", t2="TRAINING CONDITIONS (same 70/15/15 split)",
                a=f"Photographs\n{n(D['total'])}\n19 species", b="Bird detected\nand good\nquality", c="No\nduplicates",
                d=f"Curated set\n{n(D['acep'])} ({pct}%)",
                r1=f"rejects {n(rech)}: no bird {n(D['sin_ave'])}\nsmall {n(D['area'])} · blurry {n(D['borr'])}\nunderexposed {n(D['oscu'])}",
                r2=f"rejects {n(D['dup'])}\nduplicates",
                todas=f"All photographs\ntrain {n(tr[0])} · val {n(va[0])} · test {n(te[0])}",
                cur=f"Curated only\ntrain {n(tr[1])} · val {n(va[1])} · test {n(te[1])}",
                A="A · raw", Av="full photograph", B="B · crop only", Bv="bird crop",
                C="C · curated", Cv="bird crop", D="D · random control", Dv="bird crop",
                E="E · filtered", Ev="full photograph", ent="train", val="val",
                tl=f"Clean test: {n(te[1])} images (those accepted) · Full test: {n(te[0])} (all test images)",
                tD="random subset of B\n(same size as C)")


def fig1(es, ruta):
    T = textos_curacion(es, datos_curacion())   # cifras leidas de splits.csv, no escritas a mano
    fig, ax = plt.subplots(figsize=(12.2, 7.4))
    ax.set_xlim(0, 12.2); ax.set_ylim(0, 7.4); ax.axis("off")
    ax.text(0.1, 7.2, T["t1"], fontsize=13, fontweight="bold", color=AZ, va="center")
    y, h = 5.55, 1.3
    caja(ax, 0.1, y, 2.5, h, T["a"], fs=11.5, bold=True)
    caja(ax, 3.2, y, 2.3, h, T["b"], fc=GRIS)
    caja(ax, 6.1, y, 2.3, h, T["c"], fc=GRIS)
    caja(ax, 9.0, y, 3.1, h, T["d"], fs=12.5, bold=True, ec=VERDE, lw=2.6)
    flecha(ax, 2.6, y+h/2, 3.2, y+h/2); flecha(ax, 5.5, y+h/2, 6.1, y+h/2); flecha(ax, 8.4, y+h/2, 9.0, y+h/2)
    nota(ax, 4.35, y-0.1, T["r1"]); nota(ax, 7.25, y-0.1, T["r2"])
    # grupos
    ax.text(0.9, 4.35, T["t2"], fontsize=13, fontweight="bold", color=AZ, va="center")
    # A, B y D salen de todas las fotografias (D es un subconjunto al azar de B del tamano de C); C y E, del curado
    ancho, sep, hueco, yc, hc = 2.2, 0.18, 0.45, 1.25, 1.55
    xs = [0.1, 0.1 + (ancho + sep), 0.1 + 2 * (ancho + sep)]
    xs += [xs[-1] + ancho + hueco, xs[-1] + ancho + hueco + ancho + sep]
    caja(ax, xs[0], 3.25, xs[2] + ancho - xs[0], 0.8, T["todas"], fc=GRIS, fs=10.2, ec="#6b7d92", lw=1.6)
    caja(ax, xs[3], 3.25, xs[4] + ancho - xs[3], 0.8, T["cur"], fc=GRIS, fs=10.2, ec="#6b7d92", lw=1.6)
    flecha(ax, 0.45, y, 0.45, 4.05, color="#6b7d92")      # de las fotografias a "todas"
    flecha(ax, 10.55, y, 10.55, 4.05, color="#6b7d92")    # del curado a "solo curadas"
    cond = [("A", T["A"], T["Av"], 9593, 1886), ("B", T["B"], T["Bv"], 9195, 1799),
            ("D", T["D"], T["Dv"], 7327, 1688), ("C", T["C"], T["Cv"], 7327, 1688), ("E", T["E"], T["Ev"], 7327, 1688)]
    for x, (k, nom, vista, tr, va) in zip(xs, cond):
        verde = k == "C"
        caja(ax, x, yc, ancho, hc, f"{nom}\n{vista}\n{T['ent']} {fmt(tr, es)}\n{T['val']} {fmt(va, es)}",
             fc="#eaf3ea" if verde else "white", ec=VERDE if verde else AZ, fs=10.2, lw=2.4 if verde else 1.6)
        flecha(ax, x + ancho/2, 3.25, x + ancho/2, yc + hc, color="#6b7d92")
    ax.text(xs[2] + ancho/2, yc - 0.08, T["tD"], ha="center", va="top", fontsize=9, color="#555", style="italic",
            linespacing=1.3)
    ax.text(6.1, 0.35, T["tl"], ha="center", va="center", fontsize=10.5, color="#222",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff8e6", ec="#c9a227", lw=1.3))
    fig.savefig(ruta, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

def _n(x, es):
    """Entero con separador de miles: 5.525 (es) o 5,525 (en)."""
    return fmt(int(x), es)


def datos_fuentes(fuente=None):
    """Cifras de la prueba entre fuentes leidas de las salidas: resultados/splits.csv, datos/imagenes.csv (plataforma de
    cada foto) y resultados/prueba_fuentes/seleccion.csv (paso 10). fuente: funcion archivo -> 'iNaturalist'/'Macaulay'
    (por defecto, comun.fuente_por_archivo)."""
    import os
    import pandas as pd
    repo = os.environ.get("ECO_REPO", ".")
    res = os.environ.get("ECO_RES", os.path.join(repo, "resultados"))
    if fuente is None:
        sys.path.insert(0, repo)
        from comun import fuente_por_archivo
        fuente = lambda a: fuente_por_archivo(a)
    s = pd.read_csv(os.path.join(res, "splits.csv"), usecols=["archivo", "clase", "con_ave"], low_memory=False)
    s["fuente"] = fuente(s["archivo"])
    sel = pd.read_csv(os.path.join(res, "prueba_fuentes", "seleccion.csv"),
                      usecols=["clase", "uso", "curada", "descartada_por_duplicado"])
    esp = sorted(sel["clase"].unique())
    d = s[s["clase"].isin(esp)]
    D = {"esp": [e.capitalize() for e in esp], "total": len(d), "todas": s["fuente"].value_counts().to_dict(),
         "dup": int(sel["descartada_por_duplicado"].sum())}
    for f, k in (("Macaulay", "ml"), ("iNaturalist", "inat")):
        g = d[d["fuente"] == f]
        D[k] = (len(g), int(g["con_ave"].sum()), int((~g["con_ave"]).sum()))
    for u in ("train", "val", "test_misma_fuente", "test_otra_fuente"):
        g = sel[sel["uso"] == u]
        D[u] = (len(g), int(g["curada"].sum()))
    return D


def _lista_especies(esp, por_linea=3):
    return "\n".join(" · ".join(esp[i:i + por_linea]) for i in range(0, len(esp), por_linea))


def textos_fuentes(es, D):
    n = lambda x: _n(x, es)
    ml, inat = D["ml"], D["inat"]
    tr, va, t1, t2 = D["train"], D["val"], D["test_misma_fuente"], D["test_otra_fuente"]
    tod = D["todas"]
    if es:
        return dict(a=f"{n(sum(tod.values()))} fotografías\n19 especies\nMacaulay {n(tod.get('Macaulay', 0))} · iNaturalist {n(tod.get('iNaturalist', 0))}",
                    b=f"{len(D['esp'])} especies con fotografías en las dos fuentes\n(≥ 150 de Macaulay y ≥ 60 de iNaturalist, con ave): {n(D['total'])} fotografías\n" + _lista_especies(D["esp"]),
                    ml=f"Macaulay Library\n{n(ml[0])} fotografías\n{n(ml[1])} con ave ({n(ml[2])} sin ave)",
                    inat=f"iNaturalist\n{n(inat[0])} fotografías\n{n(inat[1])} con ave ({n(inat[2])} sin ave)",
                    dup=f"se quitan {n(D['dup'])} casi idénticas\na una de Macaulay",
                    tr=f"Entrenamiento\n{n(tr[0])}\n(curadas {n(tr[1])})", va=f"Validación\n{n(va[0])}\n(curadas {n(va[1])})",
                    t1=f"Prueba,\nmisma fuente\n{n(t1[0])} (curadas {n(t1[1])})", t2=f"Prueba, otra fuente\n{n(t2[0])} (curadas {n(t2[1])})")
    return dict(a=f"{n(sum(tod.values()))} photographs\n19 species\nMacaulay {n(tod.get('Macaulay', 0))} · iNaturalist {n(tod.get('iNaturalist', 0))}",
                b=f"{len(D['esp'])} species with photographs in both sources\n(≥ 150 from Macaulay and ≥ 60 from iNaturalist, with bird): {n(D['total'])} photographs\n" + _lista_especies(D["esp"]),
                ml=f"Macaulay Library\n{n(ml[0])} photographs\n{n(ml[1])} with bird ({n(ml[2])} without)",
                inat=f"iNaturalist\n{n(inat[0])} photographs\n{n(inat[1])} with bird ({n(inat[2])} without)",
                dup=f"{n(D['dup'])} near-identical to a\nMacaulay photograph removed",
                tr=f"Training\n{n(tr[0])}\n(curated {n(tr[1])})", va=f"Validation\n{n(va[0])}\n(curated {n(va[1])})",
                t1=f"Test,\nsame source\n{n(t1[0])} (curated {n(t1[1])})", t2=f"Test, other source\n{n(t2[0])} (curated {n(t2[1])})")


def fig10(es, ruta, D=None):
    T = dict(
        es=dict(a="13.353 fotografías\n19 especies\nMacaulay 8.702 · iNaturalist 4.651",
                b="6 especies con fotografías en las dos fuentes\n(≥ 150 de Macaulay y ≥ 60 de iNaturalist, con ave): 5.525 fotografías\nAnthocephala berlepschi · Bolborhynchus ferrugineifrons · Capito hypoleucus\nHapalopsittaca fuertesi · Melanerpes pulcher · Saucerottia cyanifrons",
                ml="Macaulay Library\n4.296 fotografías\n4.130 con ave (166 sin ave)", inat="iNaturalist\n1.229 fotografías\n1.168 con ave (61 sin ave)",
                part="Partición 70/15/15", dup="se quitan 369 casi idénticas\na una de Macaulay",
                tr="Entrenamiento\n2.856\n(curadas 2.400)", va="Validación\n638\n(curadas 600)",
                t1="Prueba,\nmisma fuente\n636 (curadas 596)", t2="Prueba, otra fuente\n799 (curadas 568)",
                mod="Se entrena solo con Macaulay\ncompleta · recorte · curada\n3 condiciones × 3 arquitecturas\n× 3–5 semillas = 33 modelos",
                ev="Evaluación\ncon los dos conjuntos de prueba,\natención del modelo (Grad-CAM,\nenmascarado) y repetición con recortes",
                leyenda="Verde: conjuntos de prueba, nunca usados para entrenar"),
        en=dict(a="13,353 photographs\n19 species\nMacaulay 8702 · iNaturalist 4651",
                b="6 species with photographs in both sources\n(≥ 150 from Macaulay and ≥ 60 from iNaturalist, with bird): 5525 photographs\nAnthocephala berlepschi · Bolborhynchus ferrugineifrons · Capito hypoleucus\nHapalopsittaca fuertesi · Melanerpes pulcher · Saucerottia cyanifrons",
                ml="Macaulay Library\n4296 photographs\n4130 with bird (166 without)", inat="iNaturalist\n1229 photographs\n1168 with bird (61 without)",
                part="70/15/15 split", dup="369 near-identical to a\nMacaulay photograph removed",
                tr="Training\n2856\n(curated 2400)", va="Validation\n638\n(curated 600)",
                t1="Test,\nsame source\n636 (curated 596)", t2="Test, other source\n799 (curated 568)",
                mod="Trained only on Macaulay\nfull · crop · curated\n3 conditions × 3 architectures\n× 3–5 seeds = 33 models",
                ev="Evaluation\non both test sets,\nmodel attention (Grad-CAM,\nmasking) and repeat with crops",
                leyenda="Green: test sets, never used for training"))[("es" if es else "en")]
    T.update(textos_fuentes(es, D or datos_fuentes()))   # cifras leidas de las salidas, no escritas a mano
    fig, ax = plt.subplots(figsize=(12.2, 8.6)); ax.set_xlim(0, 12.2); ax.set_ylim(0, 8.6); ax.axis("off")
    caja(ax, 0.1, 7.05, 3.7, 1.35, T["a"], fs=10.5)
    caja(ax, 4.2, 6.85, 7.9, 1.55, T["b"], fs=10, fc=GRIS)
    flecha(ax, 3.8, 7.72, 4.2, 7.72)
    caja(ax, 0.6, 4.95, 4.2, 1.15, T["ml"], fs=10.8, bold=True)
    caja(ax, 7.4, 4.95, 4.2, 1.15, T["inat"], fs=10.8, bold=True)
    flecha(ax, 5.6, 6.85, 2.7, 6.1); flecha(ax, 10.7, 6.85, 9.5, 6.1)
    # Macaulay -> particiones
    for x, w, t, fc in ((0.1, 1.6, T["tr"], "white"), (1.85, 1.6, T["va"], "white"), (3.6, 1.9, T["t1"], "#eaf3ea")):
        caja(ax, x, 2.85, w, 1.2, t, fs=9.6, fc=fc, ec=VERDE if fc != "white" else AZ, lw=2.2 if fc != "white" else 1.6)
        flecha(ax, 2.7, 4.95, x + w/2, 4.05, color="#6b7d92")
    ax.text(5.0, 4.5, T["part"], ha="left", va="center", fontsize=9.5, color="#555", style="italic")
    # iNaturalist -> prueba otra fuente
    caja(ax, 8.0, 2.85, 3.0, 1.2, T["t2"], fs=10, fc="#eaf3ea", ec=VERDE, lw=2.2)
    flecha(ax, 9.5, 4.95, 9.5, 4.05)
    ax.text(9.7, 4.5, T["dup"], ha="left", va="center", fontsize=9.2, color=ROJO, linespacing=1.35)
    # modelos y evaluacion
    caja(ax, 0.9, 0.55, 4.8, 1.55, T["mod"], fs=10, fc=GRIS)
    caja(ax, 6.7, 0.55, 5.4, 1.55, T["ev"], fs=10, fc="white")
    flecha(ax, 0.9, 2.85, 2.0, 2.1, color="#6b7d92"); flecha(ax, 2.65, 2.85, 3.0, 2.1, color="#6b7d92")
    flecha(ax, 5.7, 1.32, 6.7, 1.32)
    flecha(ax, 9.5, 2.85, 9.5, 2.1, color="#6b7d92"); flecha(ax, 4.55, 2.85, 7.6, 2.1, color="#6b7d92", rad=0.0)
    ax.text(6.1, 0.18, T["leyenda"], ha="center", va="center", fontsize=9.3, color="#555", style="italic")
    fig.savefig(ruta, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

if __name__ == "__main__":
    for es in (True, False):
        s = "es" if es else "en"
        fig1(es, f"fig_flujo_conteos_{s}.png"); fig10(es, f"fig_flujo_fuentes_{s}.png")
