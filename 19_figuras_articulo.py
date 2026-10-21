#!/usr/bin/env python3
"""Paso 19: figuras esquematicas del articulo (diagramas y figuras de una sola fotografia), en espanol e ingles.

  articulo_flujo_curacion       flujo de curacion en dos etapas (Figura 1)
  articulo_procesamiento        que se hace con una fotografia, de la original a la entrada de la red (Figura 2)
  articulo_flujo_conteos        imagenes en cada etapa y en cada condicion (Figura 3)
  articulo_entrenamiento        procedimiento de entrenamiento y los 113 modelos (Figura 4)
  articulo_flujo_fuentes        diseno de la prueba entre fuentes (Figura 6)
  articulo_control_area         control de area y escenarios de ave cortada (Figura 12)

Los codigos de cada figura estan en figuras_articulo/. Los diagramas llevan escritas las cifras publicadas
(resultados/splits.csv, resultados/prueba_fuentes/); el control de area lee resultados/revision/ (paso 14) y la
figura del procesamiento lee la fotografia de ejemplo (iNaturalist, CC BY) de originales/ y de datos_procesados/.
Escribe en <resultados>/figuras/ (espanol) y <resultados>/figuras_en/ (ingles).

Uso:  python 19_figuras_articulo.py
"""
import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

from comun import cargar_config

AQUI = Path(__file__).resolve().parent
FIG = AQUI / "figuras_articulo"
# script -> {archivo que escribe (sin _es/_en.png): nombre final}
SALIDAS = {
    "flujo_curacion.py": {"fig0_flujo": "articulo_flujo_curacion"},
    "fig_procesamiento.py": {"fig_procesamiento": "articulo_procesamiento"},
    "flujos.py": {"fig_flujo_conteos": "articulo_flujo_conteos"},
    "fig_nuevas.py": {"fig_entrenamiento": "articulo_entrenamiento", "fig_flujo_fuentes": "articulo_flujo_fuentes",
                      "fig_control_area": "articulo_control_area"},
}


def main():
    cfg = cargar_config()
    res = Path(cfg["resultados"]).resolve()
    os.environ.update(ECO_REPO=str(AQUI), ECO_DATA=str(Path(cfg["data_out"]).resolve()), ECO_RES=str(res),
                      ECO_REVISION=str(res / "revision"))
    sys.path.insert(0, str(FIG))
    for script, nombres in SALIDAS.items():
        with tempfile.TemporaryDirectory() as tmp:
            previo = os.getcwd()
            os.chdir(tmp)
            try:
                runpy.run_path(str(FIG / script), run_name="__main__")
            except FileNotFoundError as e:
                print(f"  {script}: falta un archivo ({e}); se omite")
                continue
            finally:
                os.chdir(previo)
            for origen, final in nombres.items():
                for idioma, carpeta in (("es", "figuras"), ("en", "figuras_en")):
                    f = Path(tmp) / f"{origen}_{idioma}.png"
                    if f.exists():
                        (res / carpeta).mkdir(parents=True, exist_ok=True)
                        shutil.copy(f, res / carpeta / f"{final}.png")
                        print(f"  -> {carpeta}/{final}.png")


if __name__ == "__main__":
    main()
