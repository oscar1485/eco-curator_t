"""Eco-Curator: interfaz grafica (Streamlit) del flujo de curacion.

    streamlit run app.py

No tiene logica propia de curacion: llama a las mismas funciones que 01_extraer.py y 02_filtrar_dividir.py.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# comun.py y los pasos 01 y 02, que usa la aplicacion, estan en la carpeta principal del repositorio
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

import app_info as info
import app_nucleo as nu
from app_textos import T, t

st.set_page_config(page_title="Eco-Curator", page_icon="🐦", layout="wide")
S = st.session_state
S.setdefault("idioma", "es")
S.setdefault("cfg", None)
S.setdefault("curado", None)          # (df, n_total, corruptas, firma de umbrales)
S.setdefault("semilla", 0)
S.setdefault("entrada", str(Path.home()))


def firma(cfg):
    return repr(sorted(cfg["filtros"].items())) + repr(sorted(cfg["split"].items()))


def elegir_carpeta_nativa():
    """Abre el selector de carpetas del sistema (solo si hay escritorio grafico)."""
    codigo = ("import tkinter as tk; from tkinter import filedialog; r=tk.Tk(); r.withdraw(); "
              "r.attributes('-topmost', True); print(filedialog.askdirectory() or '')")
    try:
        return subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=300).stdout.strip()
    except Exception:
        return ""


# ----------------------------------------------------------------------------- barra lateral
with st.sidebar:
    S["idioma"] = st.radio("Idioma / Language", ["es", "en"], index=["es", "en"].index(S["idioma"]),
                           format_func=lambda x: {"es": "Español", "en": "English"}[x], horizontal=True)
    L = S["idioma"]
    st.divider()
    st.caption(t("equipo", L))
    if nu.hay_gpu():
        st.success(t("con_gpu", L))
    else:
        st.warning(t("sin_gpu", L))
    st.info(t("nota_tiempos", L))
    st.divider()
    st.caption(f"Eco-Curator v{info.VERSION} · {t('pie_lateral', L)}")

st.title(t("titulo", L))
st.write(t("subtitulo", L))
p1, p2, p3, p4, p5, p6 = st.tabs(T["pasos"][L])

# ----------------------------------------------------------------------------- 1. datos
with p1:
    modo = st.radio(t("origen", L), ["carpeta", "zip"], horizontal=True,
                    format_func=lambda x: t("origen_" + x, L))
    st.caption(t("ayuda_estructura", L))
    if modo == "carpeta":
        c1, c2 = st.columns([5, 1])
        with c2:
            st.write("")
            st.write("")
            if (os.name == "nt" or os.environ.get("DISPLAY")) and st.button(t("examinar", L)):
                elegida = elegir_carpeta_nativa()
                if elegida:
                    S["entrada"] = elegida
        with c1:
            S["entrada"] = st.text_input(t("ruta_entrada", L), value=S["entrada"])
        subs = nu.subcarpetas(S["entrada"])
        n1, n2 = st.columns([5, 1])
        with n1:
            sub = st.selectbox(t("navegar", L), ["—"] + subs, key="nav_" + S["entrada"])
            if sub != "—":
                S["entrada"] = str(Path(S["entrada"]) / sub)
                st.rerun()
        with n2:
            st.write("")
            st.write("")
            if st.button(t("subir", L)):
                S["entrada"] = str(Path(S["entrada"]).parent)
                st.rerun()
    else:
        archivo = st.file_uploader(t("zip", L), type=["zip"])
        if archivo is not None and S.get("zip_nombre") != archivo.name:
            destino = Path(tempfile.mkdtemp(prefix="ecocurator_"))
            S["entrada"] = str(nu.descomprimir(archivo, destino / "entrada"))
            S["zip_nombre"] = archivo.name
        if S.get("zip_nombre"):
            st.caption(f"{t('zip_listo', L)} `{S['entrada']}`")

    inv = nu.inventario(S["entrada"])
    if inv.empty:
        st.warning(t("no_carpeta", L))
    else:
        st.success(t("inventario", L, n=int(inv["imagenes"].sum()), c=len(inv)))
        st.dataframe(inv.rename(columns={"clase": t("clase", L), "imagenes": t("imagenes", L)}),
                     hide_index=True, height=240)
        salida = st.text_input(t("ruta_salida", L), value=str(Path(S["entrada"]).parent / (Path(S["entrada"]).name + "_ecocurator")))
        with st.expander(t("detector", L)):
            sujeto = st.selectbox(t("sujeto", L), list(nu.CLASES_DETECTOR), help=t("sujeto_ayuda", L))
            pesos = st.selectbox(t("pesos", L), nu.PESOS, help=t("pesos_ayuda", L))
        if st.button(t("usar", L), type="primary"):
            S["cfg"] = nu.crear_config(S["entrada"], salida, nu.CLASES_DETECTOR[sujeto], pesos)
            S["curado"] = None
        if S["cfg"] and S["cfg"]["raw_root"] == str(Path(S["entrada"]).expanduser()):
            st.info(t("proyecto_listo", L))

cfg = S["cfg"]

# ----------------------------------------------------------------------------- 2. medir
with p2:
    if not cfg:
        st.info(t("falta_proyecto", L))
    else:
        st.write(t("medir_expl", L))
        limite = st.number_input(t("limite", L), min_value=0, value=0, step=50)
        hechas, pendientes = nu.estado_medicion(cfg, int(limite))
        st.write(t("estado", L, h=hechas, p=pendientes))
        if pendientes == 0 and hechas:
            st.success(t("nada_pendiente", L))
        if st.button(t("medir", L), type="primary", disabled=pendientes == 0):
            barra = st.progress(0.0)

            def avance(n, total, v):
                barra.progress(min(n / max(total, 1), 1.0),
                               text=t("midiendo", L, n=n, t=total, v=v, m=(total - n) / max(v, 1e-6) / 60))
            try:
                filas = nu.medir(cfg, limite=int(limite), progreso=avance)
                st.success(t("medido", L, n=len(filas), r=sum(1 for d in filas.values() if d.get("ruta_recorte"))))
                S["curado"] = None
            except ImportError:
                st.error(t("error_dep", L))

# ----------------------------------------------------------------------------- 3. filtros
with p3:
    if not cfg:
        st.info(t("falta_proyecto", L))
    elif not nu.hay_manifiesto(cfg):
        st.info(t("falta_medir", L))
    else:
        st.write(t("filtros_expl", L))
        base = nu.config_base()
        if st.button(t("restablecer", L)):
            for k in list(S):
                if str(k).startswith("f_"):
                    del S[k]
            cfg["filtros"], cfg["split"] = dict(base["filtros"]), dict(base["split"])
        F = cfg["filtros"]
        a, b = st.columns(2)
        with a:
            F["conf_min"] = st.slider(t("conf_min", L), 0.10, 0.95, float(F["conf_min"]), 0.05, key="f_conf")
            F["area_min"] = st.slider(t("area_min", L), 0.0, 20.0, float(F["area_min"]) * 100, 0.5, key="f_area") / 100
        with b:
            F["nitidez_min"] = st.slider(t("nitidez_min", L), 0.0, 500.0, float(F["nitidez_min"]), 5.0, key="f_nit")
            F["brillo_min"] = st.slider(t("brillo_min", L), 0.0, 255.0, float(F["brillo_min"]), 5.0, key="f_bri")
        with st.expander(t("avanzado", L)):
            a, b = st.columns(2)
            with a:
                F["brillo_min_rescate"] = st.slider(t("brillo_min_rescate", L), 0.0, 255.0, float(F["brillo_min_rescate"]), 5.0, key="f_br2")
                F["conf_rescate"] = st.slider(t("conf_rescate", L), 0.10, 1.0, float(F["conf_rescate"]), 0.05, key="f_cr")
            with b:
                F["hamming_global"] = st.slider(t("hamming_global", L), 0, 20, int(F["hamming_global"]), key="f_hg")
                F["hamming_recorte"] = st.slider(t("hamming_recorte", L), 0, 20, int(F["hamming_recorte"]), key="f_hr")
                F["hamming_particion"] = max(int(F["hamming_global"]) + 2, int(base["filtros"]["hamming_particion"]))
            st.caption(t("particion", L))
            x, y = st.columns(2)
            with x:
                tr = st.slider("train", 50, 90, int(round(cfg["split"]["train"] * 100)), 5, key="f_tr")
            with y:
                va = st.slider("val", 5, 25, int(round(cfg["split"]["val"] * 100)), 5, key="f_va")
            va = min(va, 95 - tr)
            cfg["split"].update(train=tr / 100, val=va / 100, test=round((100 - tr - va) / 100, 2))
            st.caption(f"train {tr} % · val {va} % · test {100 - tr - va} %")

        previa, n_total, n_corruptas = nu.vista_previa(cfg)
        st.subheader(t("previa", L))
        cuenta = previa["causa"].value_counts()
        cols = st.columns(6)
        cols[0].metric(t("total", L), len(previa))
        for col, causa in zip(cols[1:], ["sin_ave", "area_pequena", "borrosa", "oscura"]):
            col.metric(T["causas"][causa][L], int(cuenta.get(causa, 0)))
        ok = int(cuenta.get("aceptada", 0))
        cols[5].metric(t("pasa_calidad", L), ok, f"{100 * ok / max(len(previa), 1):.1f} %", delta_color="off")

        if st.button(t("aplicar", L), type="primary"):
            with st.spinner(t("aplicando", L)):
                df, n_total, corruptas = nu.curar(cfg)
                rf, rc, diag = nu.guardar(cfg, df, n_total, corruptas)
                S["curado"] = (df, diag, firma(cfg))
            st.success(f"{t('aplicado', L)} `{cfg['resultados']}`")

        if S["curado"]:
            df, diag, f0 = S["curado"]
            if f0 != firma(cfg):
                st.warning(t("desactualizado", L))
            st.subheader(t("resultado", L))
            tabla = nu.resumen_por_clase(df).rename(columns={k: v[L] for k, v in T["causas"].items()})
            st.dataframe(tabla.rename(columns={"total": t("total", L)}))
            st.caption(f"{t('fuga', L)}: {diag['fuga_entre_particiones']}")

# ----------------------------------------------------------------------------- 4. revisar
with p4:
    if not cfg:
        st.info(t("falta_proyecto", L))
    elif not S["curado"]:
        st.info(t("falta_aplicar", L))
    else:
        df = S["curado"][0]
        st.write(t("revisar_expl", L))
        a, b, c, d = st.columns([2, 2, 1, 1])
        causa = a.selectbox(t("causa", L), nu.fil.CAUSAS, format_func=lambda k: f"{T['causas'][k][L]} ({int((df['causa'] == k).sum())})")
        clase = b.selectbox(t("clase", L), ["*"] + sorted(df["clase"].unique()), format_func=lambda k: t("todas", L) if k == "*" else k)
        n = c.selectbox(t("cuantas", L), [12, 24, 48])
        d.write("")
        d.write("")
        if d.button(t("otras", L)):
            S["semilla"] += 1
        sub = df if clase == "*" else df[df["clase"] == clase]
        ej = nu.ejemplos(sub, cfg, causa, n, S["semilla"])
        if not ej:
            st.info(t("sin_ejemplos", L))
        cols = st.columns(6)
        for i, (ruta, f) in enumerate(ej):
            pie = f"{f['clase']} · conf {f['conf']:.2f}"
            if f["con_ave"]:
                pie += f" · nit {f['nitidez']:.0f} · bri {f['brillo_ave_p90']:.0f}"
            cols[i % 6].image(ruta, caption=pie, use_container_width=True)

# ----------------------------------------------------------------------------- 5. exportar
with p5:
    if not cfg:
        st.info(t("falta_proyecto", L))
    elif not S["curado"]:
        st.info(t("falta_aplicar", L))
    else:
        df, diag, f0 = S["curado"]
        if f0 != firma(cfg):
            st.warning(t("desactualizado", L))
        st.write(t("exportar_expl", L))
        vista = st.radio(t("vista", L), ["recorte", "completa"], format_func=lambda x: t("vista_" + x, L))
        lado = st.selectbox(t("tamano", L), nu.TAMANOS, help=t("tamano_ayuda", L),
                            format_func=lambda n: t("tamano_orig", L) if n == 0 else t("tamano_px", L, n=n))
        destino = st.text_input(t("destino", L), value=str(Path(cfg["resultados"]).parent / "dataset_curado"))
        zip_tambien = st.checkbox(t("hacer_zip", L))
        if st.button(t("exportar", L), type="primary"):
            barra = st.progress(0.0)
            cuenta = nu.exportar(df, cfg, destino, vista, progreso=lambda i, n: barra.progress(i / max(n, 1)), lado=int(lado))
            st.success(t("exportado", L, d=destino, a=cuenta["train"], b=cuenta["val"], c=cuenta["test"]))
            if zip_tambien:
                S["zip_salida"] = nu.comprimir(destino)
        if S.get("zip_salida") and Path(S["zip_salida"]).exists():
            with open(S["zip_salida"], "rb") as fz:
                st.download_button(t("descargar_zip", L), fz, file_name=Path(S["zip_salida"]).name)
        st.download_button(t("descargar_csv", L), df.to_csv(index=False).encode("utf-8"), file_name="manifiesto_curacion.csv")

# ----------------------------------------------------------------------------- acerca de
with p6:
    st.write(t("acerca_expl", L))
    st.subheader(t("articulo", L))
    st.markdown(f"**{info.TITULO[L]}**")
    st.caption(info.ESTADO_ARTICULO[L])
    st.subheader(t("autores", L))
    for nombre, institucion in info.AUTORES:
        st.markdown(f"- **{nombre}** — {institucion}")
    st.caption(f"{t('contacto', L)}: {info.CONTACTO}")
    st.subheader(t("financiacion", L))
    st.write(info.FINANCIACION[L])
    st.subheader(t("codigo", L))
    st.markdown(f"- {t('repositorio', L)}: <{info.REPOSITORIO}>")
    if info.DOI:
        st.markdown(f"- DOI: <https://doi.org/{info.DOI}>")
    st.markdown(f"- {t('licencia', L)}: {info.LICENCIA}  ·  {t('version', L)}: {info.VERSION}")
    st.subheader(t("citar", L))
    st.write(t("citar_expl", L))
    st.code(info.cita(L), language=None)
    st.caption(t("aviso_fotos", L))
