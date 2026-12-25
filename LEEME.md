# Eco-Curator

[![Artículo](https://img.shields.io/badge/Animals-10.3390%2Fani0004745623-blue)](https://doi.org/10.3390/ani0004745623)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23165920.svg)](https://doi.org/10.5281/zenodo.23165920)

Curación reproducible de imágenes de aves de ciencia ciudadana y su efecto sobre lo que aprende un clasificador de
especies. Este repositorio contiene el código, la configuración, la lista de imágenes y los resultados del estudio
sobre **19 especies de aves endémicas de Colombia presentes en el Tolima** (13.353 fotografías de iNaturalist y de
Macaulay Library).

*English version: [README.md](README.md).*

## Cómo usar Eco-Curator con sus propias fotografías

Hay tres formas de usarlo. Las tres ejecutan la misma curación del artículo, con los mismos umbrales, y dan el mismo
resultado.

| Forma | Conviene para | Cómo empezar |
|---|---|---|
| Línea de comandos | miles de fotografías, automatización, servidores | `pip install eco-curator` |
| Librería de Python | notebooks y scripts; probar su propio clasificador | `import eco_curator` |
| Aplicación gráfica | quien no programa; ajustar umbrales viendo el resultado | `iniciar_app.bat` en este repositorio |

La línea de comandos y la librería son las más rápidas porque no dibujan una interfaz. En un equipo sin GPU procesan
una o dos fotografías por segundo; con GPU, decenas por segundo. Las fotografías no salen de su equipo.

### Instalación

```bash
pip install eco-curator
```

Requiere Python 3.9 o superior. Instala PyTorch, Ultralytics (el detector YOLOv8), OpenCV y pandas. Para usar GPU,
instale antes PyTorch según su versión de CUDA, siguiendo <https://pytorch.org/get-started/locally/>. La primera vez
se descarga el detector (unos 50 MB).

### Cómo organizar las fotografías

Una subcarpeta por especie. El nombre de cada carpeta es el nombre de la clase:

```
mis_fotos/
├── Piranga flava/
│   ├── 0001.jpg
│   └── ...
└── Butorides virescens/
    └── ...
```

También sirve una sola carpeta con fotografías, sin subcarpetas; se trata como una única clase.

### 1. Línea de comandos

```bash
eco-curator curate mis_fotos --out curadas
```

Eco-Curator busca el ave en cada fotografía, la recorta, descarta las fotos donde no hay ave o es demasiado pequeña,
borrosa u oscura, agrupa los casi duplicados (ráfagas de fotos casi iguales) y divide el resto en 70 / 15 / 15 para
entrenamiento, validación y prueba. Los casi duplicados quedan siempre en la misma partición, de modo que la prueba
nunca contiene una copia de una foto de entrenamiento.

Muestra una tabla por especie y escribe:

| Archivo | Contenido |
|---|---|
| `curadas/dataset/` | fotografías aceptadas, en `train/especie/`, `val/especie/`, `test/especie/`, listas para cualquier framework |
| `curadas/decisions.csv` | una fila por fotografía: decisión, partición, confianza del detector, caja, nitidez, brillo y grupo de casi duplicados |
| `curadas/summary.csv` | fotografías aceptadas y descartadas por especie, y el motivo |
| `curadas/settings.json` | detector, umbrales y partición usados, para reportarlos en un artículo |
| `curadas/work/` | recortes y medidas, que se reutilizan si vuelve a ejecutar |

La columna `decision` toma uno de estos valores: `accepted` (aceptada), `no_animal_found` (sin ave), `too_small`
(ave demasiado pequeña), `blurry` (borrosa), `too_dark` (oscura) o `near_duplicate` (casi duplicada).

**Opciones**

| Opción | Valor por defecto | Qué hace |
|---|---|---|
| `--detector` | `yolov8m.pt` | detector del artículo; `yolov8n.pt` es unas 3 veces más rápido pero pierde más aves, así que úselo solo para pruebas rápidas |
| `--view` | `crop` | exportar el recorte del ave (`crop`) o la foto completa (`full`) |
| `--min-confidence` | 0.25 | confianza mínima del detector |
| `--min-area` | 0.015 | tamaño mínimo del ave, como fracción de la foto (0.015 = 1.5 %) |
| `--min-sharpness` | 60 | nitidez mínima del recorte (varianza del laplaciano) |
| `--min-brightness` | 70 | brillo mínimo sobre el ave (percentil 90, de 0 a 255) |
| `--subject` | `bird` | ver [Otros animales](#otros-animales) |

Para probar otros umbrales, vuelva a ejecutar la misma orden con los valores nuevos. El paso lento (la detección) no
se repite, porque las medidas de `curadas/work/` se reutilizan mientras las fotos y el detector sean los mismos:

```bash
eco-curator curate mis_fotos --out curadas --min-sharpness 40
```

Para obtener las versiones enmascaradas del artículo (original, solo el ave y solo el fondo):

```bash
eco-curator masks curadas                 # partición de prueba (por defecto)
eco-curator masks curadas --split all     # todas las fotografías aceptadas
```

Se guardan en `curadas/masks/<partición>/original/`, `animal_only/` y `background_only/`, con un índice `masks.csv`.

### 2. Librería de Python

Las mismas funciones se pueden llamar desde un notebook o un script:

```python
import eco_curator

decisiones = eco_curator.curate("mis_fotos", "curadas")      # devuelve decisions.csv como DataFrame de pandas
print(decisiones.attrs["summary"])                           # la tabla resumen por especie
print(decisiones["decision"].value_counts())

# La misma orden con otros umbrales y la foto completa en lugar del recorte
eco_curator.curate("mis_fotos", "curadas_completas", view="full",
                   thresholds={"min_sharpness": 40, "min_area": 0.01})

mascaras = eco_curator.make_masks("curadas", split="test")   # DataFrame: variant, class, path, box_area
```

`thresholds` acepta `min_confidence`, `min_area`, `min_sharpness` y `min_brightness`. `curate` acepta además
`detector`, `subject` y `progress`, una función que se llama como `progress(hechas, total, imagenes_por_segundo)`.

### Probar en qué se fija su clasificador

Es la prueba de enmascarado del artículo y funciona con cualquier framework (PyTorch, TensorFlow, scikit-learn…).
Usted escribe una función que recibe una lista de rutas de imágenes y devuelve una lista de nombres de clase, en el
mismo orden:

```python
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
import eco_curator

clases = sorted(p.name for p in Path("curadas/dataset/train").iterdir())
modelo = ...                                  # su modelo entrenado, en modo eval
preparar = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def predecir(rutas):
    with torch.no_grad():
        return [clases[modelo(preparar(Image.open(r).convert("RGB")).unsqueeze(0)).argmax(1).item()]
                for r in rutas]

print(eco_curator.background_reliance(predecir, "curadas"))
```

El resultado se ve así (números de ejemplo):

```
{'original': 97.8, 'animal_only': 91.2, 'background_only': 41.0, 'most_common_class': 6.1, 'photographs': 270}
```

Son exactitudes en %: con las fotos originales, con solo el ave visible y con solo el fondo visible.
`most_common_class` es lo que obtendría un modelo que siempre respondiera la especie más frecuente. Si
`background_only` está muy por encima de esa referencia, el modelo reconoce el entorno y no solo el ave. En el
artículo esto ocurrió en el 37–45 % de las fotografías con modelos entrenados con fotos completas, y en el 18–26 % con
modelos entrenados con recortes.

### 3. Aplicación gráfica

La misma curación, en español e inglés, en cinco pasos: elegir la carpeta, medir, ajustar los umbrales viendo cuántas
fotos pasan, revisar ejemplos de cada motivo de descarte y exportar. No viene con `pip install`; descargue este
repositorio y:

| Sistema | Qué hacer |
|---|---|
| Windows | doble clic en `iniciar_app.bat` |
| Linux, macOS, WSL | `bash iniciar_app.sh` |
| Entorno propio | `pip install -r app/requirements_app.txt` y luego `streamlit run app/app.py` |

Se abre en el navegador en `http://localhost:8501`. No hace la prueba de enmascarado. Más detalles en la sección
[9. Aplicación gráfica](#9-aplicación-gráfica) y en la [guía de la aplicación](docs/APP.md).

### Otros animales

El método se evaluó con aves. `--subject` (o `subject=` en Python) acepta además cat (gato), dog (perro), horse
(caballo), sheep (oveja), cow (vaca), elephant (elefante), bear (oso), zebra (cebra) y giraffe (jirafa), que el
detector reconoce pero que no hemos validado. Revise `decisions.csv` antes de usar esos resultados. No sirve para
insectos ni plantas.

---

El resto de esta guía explica cómo replicar el estudio.

**Contenido**
1. [El estudio en una página](#1-el-estudio-en-una-página)
2. [Mapa del repositorio](#2-mapa-del-repositorio)
3. [Las fotografías (`datos/`)](#3-las-fotografías-datos)
4. [Los scripts, en el orden en que se ejecutan](#4-los-scripts-en-el-orden-en-que-se-ejecutan)
5. [Resultados publicados (`resultados/`) y cómo leerlos](#5-resultados-publicados-resultados-y-cómo-leerlos)
6. [Replicar el entrenamiento](#6-replicar-el-entrenamiento)
7. [Regenerar tablas, figuras y estadística sin imágenes](#7-regenerar-tablas-figuras-y-estadística-sin-imágenes)
8. [Configuración (`config.json`)](#8-configuración-configjson)
9. [Aplicación gráfica](#9-aplicación-gráfica)
10. [Lo que no está en el repositorio](#10-lo-que-no-está-en-el-repositorio)
11. [Autores, artículo, financiación, licencia y cita](#11-autores-artículo-financiación-licencia-y-cita)

---

## 1. El estudio en una página

**Pregunta.** ¿Curar las imágenes (detectar y recortar el ave, quitar fotografías de mala calidad y casi duplicadas)
cambia lo que aprende un clasificador de especies, y no solo su exactitud?

**Flujo.** Cada fotografía pasa por: detección del ave con YOLOv8m → recorte cuadrado del ave (margen del 10 %) →
medidas (nitidez, brillo, huella perceptual) → filtros de calidad → agrupación de casi duplicados → partición
70 / 15 / 15 en entrenamiento / validación / prueba **por grupo de duplicados**, de modo que ninguna ráfaga de fotos
casi iguales queda repartida entre entrenamiento y prueba.

**Cinco condiciones de entrenamiento** (las mismas imágenes de prueba para todas):

| Condición | Imágenes de entrenamiento | Lo que ve el modelo |
|---|---|---|
| `A_cruda_completa` | todas | foto completa |
| `B_recorte` | todas las que tienen ave detectada | recorte del ave |
| `C_curada` (Eco-Curator) | las que pasan los filtros, una por grupo de duplicados | recorte del ave |
| `D_control_aleatorio` | submuestra aleatoria de B del tamaño de C | recorte del ave |
| `E_filtrada_completa` | las mismas de C | foto completa |

D separa el efecto de *cuáles* imágenes se quitan del de *cuántas*; E separa el filtrado del recorte. Todas las
condiciones reciben el mismo número de pasos de optimización que A.

**Modelos.** MobileNetV3-Large, EfficientNet-B0 y ConvNeXt-Tiny (pesos de ImageNet), entrada de 224 × 224, varias
semillas.

**Dos conjuntos de prueba**, comunes a todas las condiciones: `test_completo` (las 1.874 fotos de prueba) y
`test_limpio` (las 1.702 que pasan los filtros de calidad).

**Análisis.** Macro-F1 y exactitud; prueba de enmascarado (original / solo ave / solo fondo) y Grad-CAM dentro de la
caja del ave, para ver si el modelo usa el ave o el fondo; prueba entre fuentes (entrenar con Macaulay Library,
probar con iNaturalist); intervalos de confianza por remuestreo y pruebas de McNemar con corrección de Holm.

El recorrido de cada versión de una imagen (original, 512 px, recorte, 224 × 224) y lo que descarta cada filtro está
en [docs/FLUJO_DE_IMAGENES.md](docs/FLUJO_DE_IMAGENES.md).

---

## 2. Mapa del repositorio

### El flujo, de un vistazo

```mermaid
flowchart LR
  A["<b>1 · Datos</b><br/>00a–00d<br/>obtener y verificar<br/>las fotografías"] --> B["<b>2 · Curación</b><br/>01 detección, recorte, medidas<br/>02 filtros, duplicados,<br/>partición, condiciones A–E"]
  B --> C["<b>3 · Entrenamiento</b><br/>03 entrenar (80 modelos)<br/>04 resumir"]
  B --> E["<b>5 · Prueba entre fuentes</b><br/>10 entrenar con Macaulay (33 modelos)<br/>11 evaluar con recortes<br/>12 enmascarado y Grad-CAM"]
  C --> D["<b>4 · Qué mira el modelo</b><br/>06 enmascarado y Grad-CAM<br/>13 control de área"]
  D --> F["<b>6 · Estadística</b><br/>14 intervalos, McNemar–Holm,<br/>escenarios"]
  E --> F
  F --> G["<b>7 · Artículo</b><br/>07, 09, 18, 19 figuras<br/>17 tablas S1–S12"]
```

| Etapa | Scripts | Qué deja (en `resultados/`, salvo que se indique) |
|---|---|---|
| 1 · Datos | `00a`–`00d`, `00_verificar_entorno.py` | las fotografías en `originales/`, a partir de la lista `datos/imagenes.csv` |
| 2 · Curación | `01`, `02` (y `05` hojas de contacto, `08` listas por condición) | `manifiesto.csv`, `splits.csv`, `resumen_*.csv`, `hojas/`, `listas/` |
| 3 · Entrenamiento | `03`, `04` | `entrenamientos/`, `tabla_resultados.csv`; pesos en `modelos/principal/` |
| 4 · Qué mira el modelo | `06`, `13` | `explicabilidad/` |
| 5 · Prueba entre fuentes | `10`, `11`, `12` | `prueba_fuentes/`; pesos en `modelos/fuentes/` |
| 6 · Estadística | `14`; análisis añadidos en la revisión del artículo: `21`–`28` | `revision/` (Tablas S1–S19), `figuras*/curvas_aprendizaje.*` |
| 7 · Figuras y tablas del artículo | `07`, `09`, `17`, `18`, `19` (y `05`, figura 9) | `figuras/`, `figuras_en/`, `Eco-Curator_Supplementary_Tables_S1-S19.xlsx`, `Eco-Curator_Tablas_suplementarias_S1-S12.xlsx` |
| Herramientas | `replicar.py` (todo en orden), `16` (comparar una réplica), `15` (paquete para revisores), `verificar_datos.py` | — |

El número de cada script es su lugar en el flujo; `replicar.py` los ejecuta en ese orden (sección 6).

### Carpetas y archivos

```
eco-curator/
├── README.md, LEEME.md           esta guía (inglés / español)
├── CITATION.cff, LICENSE         cómo citar; licencia MIT del código
│
├── 00a … 00d_*.py                etapa 1: obtener y verificar las fotografías                 → sección 4
├── 00_verificar_entorno.py       librerías, GPU, rutas
├── 01 … 28_*.py                  etapas 2 a 7: curación, entrenamiento, análisis, figuras y tablas → sección 4
├── replicar.py                   ejecuta todo el estudio con una sola orden                   → sección 6
├── verificar_datos.py            qué datos de cada paso están en disco; versiones de las librerías
├── comun.py, comun_dataset.py    funciones compartidas (rutas, huella perceptual, condiciones)
├── figuras_articulo/             código de las figuras esquemáticas del artículo (lo usa el paso 19)
│
├── config.json                   umbrales e hiperparámetros del artículo; salidas a replica/   → sección 8
├── config_articulo.json          mismos parámetros, apunta a los resultados publicados (resultados/)
├── requirements.txt              librerías (sin versión fija)
├── requirements-lock.txt         versiones exactas usadas en el artículo
│
├── datos/                        LA LISTA DE IMÁGENES (sin imágenes)                          → sección 3
│   ├── imagenes.csv              las 13.353 fotografías: fuente, número, autor, licencia, huella
│   ├── especies.csv              las 19 especies y sus carpetas
│   └── macaulay/catalogo_ML.csv  los 8.702 números de catálogo de Macaulay Library a solicitar
├── resultados/                   RESULTADOS PUBLICADOS del artículo (CSV, JSON, figuras)     → sección 5
├── modelos/                      PESOS de los 113 modelos entrenados (Git LFS)                → sección 5.8
│
├── docs/                         documentación detallada
│   ├── DATOS.md                  qué lee y escribe cada script, y cuánto tarda
│   ├── FLUJO_DE_IMAGENES.md      cómo se produce cada versión de una imagen y qué condición la usa
│   └── APP.md                    guía de la aplicación gráfica
│
├── iniciar_app.bat / .sh         abre la aplicación gráfica (doble clic en Windows)           → sección 9
├── app/                          código de la aplicación y su instalación (PyTorch con o sin GPU)
├── .streamlit/                   configuración de la aplicación
│
└── historial/                    cómo se ejecutaron originalmente los experimentos (hoy: replicar.py)
    ├── correr_experimentos.sh    bucle de entrenamientos (condiciones × modelos × semillas), Linux/WSL
    ├── correr_revision.sh        experimentos de la revisión interna (semillas extra, enmascarado, control de área)
    └── Fase1_resultados.ipynb    cuaderno que solo lee resultados/ y muestra tablas y figuras
```

Carpetas que se crean al ejecutar el código (no se versionan): `originales/` (las fotografías) y `replica/` (su
réplica: imágenes procesadas, pesos de los modelos, tablas y figuras).

---

## 3. Las fotografías (`datos/`)

Las fotografías pertenecen a sus autores y **no se redistribuyen**: todas las de Macaulay Library y 1.298 de
iNaturalist tienen «todos los derechos reservados». El repositorio contiene la lista y los scripts para obtenerlas de
las plataformas de origen.

| Fuente | Fotografías | Cómo se obtienen |
|---|---:|---|
| iNaturalist | 4.651 | descarga directa: `python 00b_descargar_inaturalist.py` (~10 min) |
| Macaulay Library | 8.702 | solicitud gratuita para investigación: `python 00c_macaulay.py --preparar-solicitud`, enviada en <https://support.ebird.org> → *Submit a ticket* → *The Macaulay Library (Media Requests)*; luego `python 00c_macaulay.py --importar CARPETA` |

Macaulay Library no permite descargar desde su web fotografías de otros autores (Términos de uso de Cornell Lab,
secciones II y III); por eso ningún script las descarga.

### `datos/imagenes.csv` — una fila por fotografía

| Columna | Significado |
|---|---|
| `especie`, `carpeta_raw` | especie (clase) y carpeta dentro de `originales/` (`AMAZILIA CYANIFRONS` es una carpeta sinónima que se une a `SAUCEROTTIA CYANIFRONS`) |
| `archivo` | nombre con el que se guarda: `inat_<N>.jpg` o `ml_<N>.jpg` |
| `archivo_estudio` | nombre de la fotografía en el estudio; clave de unión con `archivo` de `resultados/splits.csv` y `manifiesto.csv` (la usan los pasos 05, 09 y 18 para consultar la licencia) |
| `fuente`, `tipo_id`, `id_origen` | plataforma; tipo de número (`observacion` o `foto` en iNaturalist, `ml_asset` en Macaulay) y el número |
| `url_referencia`, `observacion`, `foto_id` | página pública de la fotografía y sus identificadores |
| `autor`, `atribucion`, `licencia` | autor, texto de atribución para citar, licencia |
| `fecha`, `pais`, `localidad`, `ancho`, `alto` | fecha, lugar y tamaño original (de la plataforma) |
| `phash_global` | huella perceptual de 64 bits (hexadecimal). Un archivo descargado se acepta como la misma fotografía si la distancia de Hamming es ≤ 6 |
| `como_obtener` | descarga directa o solicitud a Macaulay Library |

**Relación con los resultados publicados.** Los resultados, pesos y predicciones que hay ahora en `resultados/` y
`modelos/` se obtuvieron con un conjunto que coincide con esta lista en 10.251 fotografías; las otras 3.102 son
fotografías de Macaulay Library de la misma especie.

---

## 4. Los scripts, en el orden en que se ejecutan

| Paso | Script | Qué hace | Escribe (en la carpeta `resultados` de la configuración) |
|---|---|---|---|
| 0a | `00a_preparar_dataset.py` | crea `originales/<ESPECIE>/` y resume lo que hay que obtener | — |
| 0b | `00b_descargar_inaturalist.py` | descarga las fotografías de iNaturalist, 8 hilos, reanudable, verificada por huella | `descarga_inaturalist.csv` |
| 0c | `00c_macaulay.py` | `--preparar-solicitud`: archivo y texto de la solicitud; `--importar`: lo recibido | `solicitud_macaulay/`, `macaulay_importacion.csv` |
| 0d | `00d_verificar_dataset.py` | comprueba que `originales/` tiene exactamente las 13.353 fotografías | `verificacion_dataset.csv` |
| 0 | `00_verificar_entorno.py` | librerías, GPU, rutas, fotografías por especie | — |
| 1 | `01_extraer.py` | detección con YOLOv8m, foto completa ≤ 512 px y recorte del ave; medidas | `manifiesto.csv`, `extraccion_info.json` |
| 2 | `02_filtrar_dividir.py` | filtros, casi duplicados, partición, condiciones A–E | `splits.csv`, `resumen_*.csv`, `diagnostico.json`, `pares_duplicados.csv` |
| 3 | `03_entrenar.py` | entrena una condición × modelo × semilla (lo repiten `replicar.py` y `historial/correr_experimentos.sh`) | `entrenamientos/<corrida>/` |
| 4 | `04_resumir.py` | media y desviación entre semillas; diferencia con A | `tabla_resultados.csv`, `tabla_por_corrida.csv` |
| 5 | `05_hojas_contacto.py` | hojas de contacto para inspección visual (imágenes de terceros, no se versionan) | `hojas/` |
| 6 | `06_explicabilidad.py` | enmascarado y Grad-CAM dentro de la caja del ave | `explicabilidad/` |
| 7 | `07_figuras.py` | figuras del artículo (`--idioma es` / `en`) | `figuras/`, `figuras_en/` |
| 8 | `08_exportar_datasets.py` | listas (o carpetas) de imágenes de cada condición | `listas/` |
| 9 | `09_figuras_ejemplos.py` | figuras de ejemplo con fotos de iNaturalist de licencia abierta y sus créditos | `figuras*/` |
| 10 | `10_prueba_fuentes.py` | prueba entre fuentes: entrenar con Macaulay Library, probar con Macaulay y con iNaturalist | `prueba_fuentes/` |
| 11 | `11_evaluar_con_recortes.py` | evalúa cada modelo de la prueba entre fuentes con recortes del ave | `prueba_fuentes/evaluacion_recortes_*` |
| 12 | `12_explicabilidad_fuentes.py` | enmascarado y Grad-CAM en la prueba entre fuentes | `prueba_fuentes/explicabilidad_fuentes_*` |
| 13 | `13_control_area.py` | revisión: cada modelo evaluado con las dos vistas, para que el fondo disponible sea el mismo | `explicabilidad/control_area_*` |
| 14 | `14_estadistica_revision.py` | IC por remuestreo, McNemar–Holm, luminancia por especie, fuentes por especie, t de Welch, control de área, escenarios de ave cortada | `revision/` (Tablas S1–S12) |
| 15 | `15_empaquetar_revision.py` | paquete de acceso restringido para revisores (imágenes, listas, SHA-256); no se publica | fuera del repositorio |
| 16 | `16_comparar_con_articulo.py` | compara una réplica con las cifras publicadas | `comparacion_*.csv` |
| 17 | `17_tablas_suplementarias.py` | tablas suplementarias S1–S12 del artículo (español e inglés) a partir de `revision/` | `Eco-Curator_*_S1-S12.xlsx` |
| 18 | `18_panel_gradcam.py` | panel de ejemplos Grad-CAM del artículo (solo fotografías con licencia CC0/CC BY) | `explicabilidad/fig14_panel_gradcam_*_es/en.png`, `creditos_panel_gradcam.csv` |
| 19 | `19_figuras_articulo.py` | figuras esquemáticas del artículo (flujogramas, procesamiento de una fotografía, control de área); código en `figuras_articulo/` | `figuras/fig01–fig06, fig12_*.png`, `figuras_en/` (mismos nombres) |
| 20 | `20_tablas_articulo.py` | tablas 10–12 del artículo (prueba entre fuentes y escenarios de recorte), español e inglés | `resultados/tablas_articulo/tabla10–12_es/en.csv` |
| 21 | `21_sensibilidad_umbrales.py` | sensibilidad de la curación a los umbrales (Tabla S11): repite filtros y casi duplicados sobre `manifiesto.csv`, un umbral cada vez, sin reentrenar | `revision/sensibilidad_umbrales*.csv` |
| 22 | `22_analisis_por_especie.py` | análisis por especie (Tabla S12): F1 por especie, correlación del cambio de F1 con la aceptación, dispersión entre especies | `revision/por_especie_*.csv` |
| 23 | `23_lineas_base_enmascarado.py` | líneas de base de azar con clases desbalanceadas y sensibilidad de la prueba de enmascarado a las detecciones | `revision/lineas_base_azar.csv`, `revision/enmascarado_sensibilidad*.csv` (Tabla S16) |
| 24 | `24_esfuerzo_entrenamiento.py` | esfuerzo de entrenamiento con parada temprana (épocas, pasos), su relación con el macro-F1 y curvas de aprendizaje | `revision/esfuerzo_entrenamiento*.csv` (Tabla S14), `figuras*/curvas_aprendizaje.*` (Figura S1) |
| 25 | `25_composicion_por_especie.py` | detección y aceptación por especie, desbalance de clases, composición del control D y de la prueba entre fuentes | `revision/composicion_*.csv`, `revision/desbalance_clases.csv` (Tablas S17 y S18) |
| 26 | `26_por_especie_arquitectura.py` | exactitud, F1 y prueba de enmascarado por especie, arquitectura y condición | `revision/por_especie_arquitectura*.csv` (Tabla S19) |
| 27 | `27_equivalencia.py` | pruebas de equivalencia (TOST) sobre el bootstrap pareado del paso 14 | `revision/equivalencia_macro_f1.csv` (Tabla S15) |
| 28 | `28_escalabilidad.py` | costo y escalabilidad de la etapa de decisión (tiempo, memoria, pares comparados, extrapolación) | `revision/escalabilidad_*` (Tabla S13) |

Tiempos, entradas y salidas de cada paso: [docs/DATOS.md](docs/DATOS.md).

---

## 5. Resultados publicados (`resultados/`) y cómo leerlos

Todo lo que hay aquí lo produjeron los scripts anteriores con `config_articulo.json`. Los porcentajes están en escala
0–100 salvo que se indique otra cosa. Las carpetas de cada corrida se llaman `<condición>__<modelo>__s<semilla>`
(p. ej. `C_curada__mobilenet_v3_large__s0`). La columna `origen` de varios archivos conserva la ruta absoluta que
tenía la fotografía en el equipo de los autores (`/home/aves/datasets_shared/aves_tolima/raw/<ESPECIE>/<archivo>`);
solo importan las dos últimas partes.

### 5.1 Curación (pasos 1, 2 y 8)

| Archivo | Contenido y cómo leerlo |
|---|---|
| `manifiesto.csv` (`.jsonl` es lo mismo, un JSON por línea) | una fila por fotografía (13.353): tamaño, confianza de YOLO `conf`, número de aves `n_aves`, caja del ave `x1 y1 x2 y2`, área caja/foto `area_ratio`, `nitidez` (varianza del laplaciano del recorte de 256 px), medidas de brillo (`brillo_*`; `brillo_ave_p90` = percentil 90 dentro de la caja), `phash_global` / `phash_recorte` y las rutas de la foto completa de 512 px y del recorte |
| `splits.csv` | el manifiesto más la decisión del curador: `con_ave`, `area_pequena`, `borrosa`, `oscura`, `rescatada_melanica` (ave oscura que se conserva porque la confianza de YOLO es ≥ 0,70), `grupo_dup` (grupo de duplicados), `curada` (aceptada), `causa` (`aceptada`, `duplicado`, `sin_ave`, `area_pequena`, `borrosa`, `oscura`), `particion` (`train` 9.593 / `val` 1.886 / `test` 1.874) y `control_D` (entra en el control aleatorio) |
| `resumen_filtros.csv` | por especie: fotos descartadas por cada causa y tasa de aceptación (total: 10.717 aceptadas, 80,3 %) |
| `resumen_condiciones.csv` | por especie: imágenes de cada condición en entrenamiento y validación, y de cada conjunto de prueba |
| `pares_duplicados.csv` | cada casi duplicado descartado con la foto que se conservó (`ref_duplicado`) y las distancias de Hamming |
| `diagnostico.json` | umbrales usados, conteos por causa, cuantiles de las medidas, tamaño de los grupos y comprobación de que ningún grupo de duplicados cruza particiones (`fuga_entre_particiones`) |
| `extraccion_info.json` | fecha, tiempo, imágenes por segundo, GPU, versiones y configuración de la extracción |
| `listas/<condición>_<partición>.csv` | lista exacta de imágenes de cada condición: `imagen` es la ruta relativa a la carpeta de imágenes procesadas (`recorte/…` o `completa/…`); `resumen_listas.csv` cuenta imágenes y clases por lista |

### 5.2 Experimento principal (pasos 3 y 4)

| Archivo | Contenido y cómo leerlo |
|---|---|
| `tabla_resultados.csv` | **el resultado principal**: por `modelo`, `test` y `condicion`, media y desviación entre semillas de `accuracy` y `macro_f1` (%), y `delta_f1_vs_A` = diferencia pareada de macro-F1 con la condición A (positiva = mejor que A) |
| `tabla_por_corrida.csv` | lo mismo por corrida (una fila por modelo × condición × semilla × test), además de `balanced_accuracy` |
| `entrenamientos/<corrida>/metricas.json` | configuración, mejor época, macro-F1 de validación, parámetros, tiempo de entrenamiento, GPU y, para cada conjunto de prueba: exactitud y macro-F1 (escala 0–1), recall y soporte por clase, matriz de confusión |
| `entrenamientos/<corrida>/historial.csv` | por época: pérdida de entrenamiento, exactitud y macro-F1 de validación, minutos |
| `entrenamientos/<corrida>/predicciones_test_*.csv` | por foto de prueba: clase real, clase predicha y confianza (0–1). La estadística de la sección 5.5 se calcula a partir de estos archivos |

Hay 80 corridas: 5 condiciones × 3 arquitecturas × semillas 0–2, más las semillas 3–9 de MobileNetV3-Large añadidas
en la revisión interna del estudio. `tabla_resultados.csv` promedia todas las semillas disponibles (columna `semillas`: 10 para
MobileNetV3-Large, 3 para las otras dos).

### 5.3 Qué mira el modelo (paso 6)

`explicabilidad/`, un archivo por arquitectura:

| Archivo | Contenido |
|---|---|
| `enmascarado_resumen_<modelo>.csv` | exactitud y macro-F1 (%) por condición para `original`, `solo_ave` (se borra todo lo que está fuera de la caja del ave) y `solo_fondo` (se borra la caja del ave). Una exactitud alta con `solo_fondo` significa que el modelo usa el fondo |
| `enmascarado_por_corrida_*`, `enmascarado_por_clase_*` | lo mismo por semilla y por especie (recall) |
| `gradcam_resumen_<modelo>.csv`, `gradcam_por_corrida_*` | `energia_en_caja` (% de la activación de Grad-CAM dentro de la caja del ave), `area_caja` (% de la imagen que ocupa la caja) y `concentracion` = energía / área (> 1: el modelo mira el ave más de lo esperable por azar) |
| `control_area_por_corrida.csv` (paso 13) | cada modelo evaluado con las dos vistas: `vista_entrenamiento` / `vista_evaluacion`, `variante` (original / solo ave / solo fondo), exactitud, macro-F1 y área de la caja. Comparar modelos con la **misma** `vista_evaluacion` elimina el efecto de cuánto fondo muestra cada vista |
| `control_area_predicciones.csv.gz` | la predicción de cada imagen detrás del archivo anterior (para pruebas pareadas) |

Los archivos de MobileNetV3-Large cubren las semillas 0–9; los de las otras arquitecturas, las semillas 0–2.

### 5.4 Prueba entre fuentes (pasos 10 a 12)

`prueba_fuentes/`: 8 especies con suficientes fotos en las dos fuentes (la plataforma de cada foto se toma de
`datos/imagenes.csv`); modelos entrenados solo con Macaulay Library
y evaluados con Macaulay (`test_misma_fuente`) y con iNaturalist (`test_otra_fuente`, tras quitar las fotos publicadas
en las dos plataformas). Condiciones: `completa`, `recorte`, `curada`.

| Archivo | Contenido |
|---|---|
| `seleccion.csv` | las 7.704 fotografías con ave consideradas, con `fuente` y `uso` (`train`, `val`, `test_misma_fuente`, `test_otra_fuente`) y `descartada_por_duplicado` |
| `resumen_por_corrida.csv`, `resumen_completo.csv` | exactitud y macro-F1 por corrida en cada prueba (todas las imágenes / solo curadas) y `caida_f1` = macro-F1 en la misma fuente menos en la otra (la pérdida al generalizar) |
| `resumen.csv` | media y desviación entre semillas (dos filas de encabezado: métrica, y luego `mean` / `std`) |
| `evaluacion_recortes_*` | los mismos modelos evaluados con recortes del ave (entrada encuadrada, el uso previsto) |
| `explicabilidad_fuentes_*` | enmascarado y Grad-CAM en esta prueba |
| `<corrida>/metricas.json`, `<corrida>/historial.csv` | por corrida, como en 5.2 |
| `<corrida>/predicciones_test_{misma,otra}_fuente__{todas,curadas}.csv` | por foto de prueba: clase real y predicha, para cada conjunto de prueba |

### 5.5 Estadística de la revisión interna (paso 14)

`revision/` (las tablas suplementarias S1–S12 del artículo las reúne el paso 17 en
`Eco-Curator_Tablas_suplementarias_S1-S12.xlsx` y `Eco-Curator_Supplementary_Tables_S1-S12.xlsx`):

| Archivo | Contenido |
|---|---|
| `f1_ic_bootstrap.csv` | macro-F1 con IC del 95 % (2.000 remuestreos de las imágenes de prueba) por test, arquitectura y condición |
| `diferencias_ic_bootstrap.csv` | diferencias pareadas entre condiciones (`par`, p. ej. `C-A`) con IC, p por remuestreo y p corregido por Holm |
| `mcnemar_holm.csv` | McNemar exacto por arquitectura, par y semilla: imágenes que solo acierta el primer / el segundo modelo; p y p de Holm |
| `luminancia_por_especie.csv` | efecto del criterio de oscuridad por especie (percentil 35 de todo el recorte frente a percentil 90 en la caja) |
| `aceptacion_fuente_por_especie.csv`, `aceptacion_fuente_resumen.json` | tasa de aceptación por fuente dentro de cada especie |
| `fuentes_f1_ic.csv`, `fuentes_diferencias_ic.csv`, `fuentes_por_especie.csv` | prueba entre fuentes con IC, diferencias pareadas y exactitud por especie |
| `solo_fondo_pruebas.csv` | exactitud con solo el fondo: prueba t de Welch entre condiciones a través de las semillas, con Holm |
| `control_area_pruebas.csv` | control de área: exactitud con solo el fondo con la misma vista de evaluación (foto completa o recorte) para todos los modelos, prueba t de Welch entre semillas, con Holm (Tabla S9) |
| `escenarios_ave_cortada.csv`, `escenarios_distribucion.csv` | exactitud (original, solo ave, solo fondo) según qué parte de la caja del ave queda dentro del recorte central de 224 × 224 con que se evalúa la foto completa (Tabla S10) |
| `tiempos.csv` | minutos de entrenamiento, mejor época, imágenes y pasos por corrida |
| `cifras_texto.json`, `reflejo_borde_exactitud.csv` | cifras del texto que salen directamente de los datos: recortes completados reflejando el borde y su exactitud, curadas con varias detecciones, imágenes sin detección, rango de aceptación por especie |
| `verificacion_referencias.md` | comprobación de cada referencia del manuscrito contra su fuente |

Toda la estadística usa todas las semillas disponibles para las cinco condiciones de cada arquitectura (10 para
MobileNetV3-Large, 3 para EfficientNet-B0 y ConvNeXt-Tiny; columna `semillas`). McNemar se hace por semilla y se
corrige por Holm sobre todas las pruebas de cada conjunto de prueba.

### 5.6 Figuras y otros archivos

| Ruta | Contenido |
|---|---|
| `figuras/` (español), `figuras_en/` (inglés) | Solo las figuras del artículo, PNG a 300 ppp y con el nombre del artículo: `fig01_flujo` a `fig08_ejemplos_causas`, `fig10_macro_f1_mobilenet_v3_large`, `fig11_enmascarado_mobilenet_v3_large`, `fig12_control_area` y `fig13_gradcam_en_caja_mobilenet_v3_large` (las figuras 10, 11 y 13 son de MobileNetV3-Large; las otras dos arquitecturas están en las tablas 7 y 8). La figura 9 (`hojas/`) y la 14 (`explicabilidad/`) no se versionan porque contienen fotografías de terceros. `07_figuras.py --modelo <arquitectura>` dibuja las figuras 10, 11 y 13 de otra arquitectura, y `--extra` añade gráficas de apoyo que no están en el artículo (`extra_*`: curvas de validación, recall por especie, matrices de confusión) |
| `figuras*/creditos_figuras_ejemplos.csv`, `licencias_inat.json` | autor, licencia y atribución de las fotos de iNaturalist con licencia abierta que aparecen en `fig8` y `fig9` (paso 9) |
| `verificacion_datos.json` | datos presentes de cada paso y versiones de las librerías cuando se produjeron los resultados |

### 5.7 Trazabilidad: cómo se ejecutaron los resultados publicados

| Archivo | Qué registra |
|---|---|
| `registros/corrida.log` | salida de consola de la primera tanda de entrenamientos (2 de octubre de 2026): MobileNetV3-Large, semillas 0–2, cada época |
| `registros/corrida2.log` | EfficientNet-B0 y ConvNeXt-Tiny, semillas 0–2 (2 y 3 de octubre de 2026) |
| `registros/corrida_revision.log` | tanda de la revisión interna (9 de octubre de 2026, `historial/correr_revision.sh`): semillas 3–9 de MobileNetV3-Large, enmascarado con 10 semillas, control de área, comprobación de datos |
| `prueba_fuentes/*.log` | salida de consola de los pasos 10, 11 y 12 |
| `verificacion_datos.log`, `verificacion_datos.json` | entorno (Python 3.10.21, torch 2.14.0, ultralytics 8.4.164, RTX 4070 Laptop, WSL2) y datos presentes en cada comprobación |
| `extraccion_info.json` | extracción de las 13.353 fotografías el 2 de octubre de 2026: 285 s, 47 imágenes/s |
| `entrenamientos/<corrida>/metricas.json` | la configuración completa que usó cada corrida, su GPU y su tiempo de entrenamiento |

### 5.8 Pesos de los modelos (`modelos/`)

Los pesos de todos los modelos publicados, guardados con Git LFS (instálelo con `git lfs install` antes de clonar; si
no, los archivos llegan como pequeños punteros de texto): 4,0 GB en total.

| Ruta | Contenido |
|---|---|
| `modelos/principal/<condición>__<modelo>__s<semilla>.pt` | los 80 modelos del experimento principal (resultados en `resultados/entrenamientos/<mismo nombre>/`) |
| `modelos/fuentes/<condición>__<modelo>__s<semilla>.pt` | los 33 modelos de la prueba entre fuentes (resultados en `resultados/prueba_fuentes/<mismo nombre>/`) |
| `modelos/catalogo_modelos.csv` | una fila por modelo: condición, arquitectura, semilla, tamaño, SHA-256, mejor época y la macro-F1 que obtuvo |
| `modelos/SHA256SUMS.txt` | sumas de comprobación (`cd modelos && sha256sum -c SHA256SUMS.txt`) |

Cada archivo es el `state_dict` de PyTorch de la arquitectura de torchvision con una salida de 19 clases, 6 en los modelos de la prueba entre fuentes (función `crear_modelo` de
`03_entrenar.py`, que también los carga). Con `config_articulo.json` (claves `pesos_principal` y
`pesos_fuentes`) los pasos 06, 11, 12 y 13 usan directamente estos pesos, de modo que un auditor puede recalcular el
enmascarado, Grad-CAM, el control de área y la evaluación entre fuentes sin reentrenar (siguen haciendo falta las
imágenes procesadas: ejecute antes los pasos 00a–01).

No se incluyen, a propósito: las hojas de contacto y los paneles de Grad-CAM (`hojas/`, `explicabilidad/fig14_panel_gradcam_*`),
porque muestran fotografías de terceros; ni los archivos de un intento anterior de reconstruir el dataset
(`inventario_raw.csv`, `macaulay_para_descargar.csv`, `reconstruccion_inat.csv`), reemplazado por los pasos 00a–00d.

---

## 6. Replicar el entrenamiento

**Necesita:** Python 3.10 o superior, una GPU NVIDIA (probado con una RTX 4070 Laptop de 8 GB) y unos 15 GB libres.
Unas 15 h de entrenamiento en esa GPU; se puede interrumpir y continuar.

```bash
# 1) PyTorch según su CUDA, desde https://pytorch.org/get-started/locally/
#    (el artículo usó torch 2.14.0 y torchvision 0.29.0)
# 2) el resto, con las versiones exactas del artículo:
pip install -r requirements-lock.txt

# 3) las fotografías (sección 3)
python 00a_preparar_dataset.py
python 00b_descargar_inaturalist.py
python 00c_macaulay.py --preparar-solicitud      # envíe la solicitud; cuando lleguen los archivos:
python 00c_macaulay.py --importar CARPETA_RECIBIDA
python 00d_verificar_dataset.py                  # debe indicar 13.353 de 13.353 verificadas

# 4) todo lo demás, con una sola orden (Windows, Linux, macOS o WSL)
python replicar.py --prueba                      # comprobación de ~15 min: dataset, GPU, detección, partición, un entrenamiento corto
python replicar.py                               # todo el estudio; si se detiene: python replicar.py --desde ETAPA
```

`replicar.py` ejecuta: verificación del dataset (00d) → entorno (00) → detección y recortes (01) → filtros, partición
y listas (02, 08) → 5 condiciones × 3 arquitecturas × 3 semillas y 7 semillas más de MobileNetV3 (03) → tabla de
resultados (04) → enmascarado y Grad-CAM de las tres arquitecturas (06) → control de área (13) → prueba entre fuentes
(10, 11, 12) → estadística (14) → tablas suplementarias (17) → figuras (07, 09) y hojas de contacto (05) →
comparación con el artículo (16). Al relanzarlo se saltan los entrenamientos ya
terminados.

Todo se escribe en `replica/` (`replica/resultados/` y `replica/datos_procesados/`); `resultados/` nunca se
sobrescribe. Al final, `replica/resultados/comparacion_con_articulo.csv` pone lado a lado la macro-F1 publicada y la
obtenida.

**Cómo se ve una ejecución.** En el equipo de los autores (RTX 4070 Laptop, WSL2) la extracción tardó 5 min
(47 imágenes/s) y cada entrenamiento tardó en promedio 6,7 min con MobileNetV3-Large, 10,4 min con EfficientNet-B0 y
17,1 min con ConvNeXt-Tiny: 12,4 h para las 80 corridas, más unas 2 h de la prueba entre fuentes. En cada corrida la
consola muestra la pérdida, la exactitud y la macro-F1 de validación de cada época, igual que en
`resultados/registros/corrida.log`; el entrenamiento se detiene tras 8 épocas sin mejora.

**Qué esperar.** Porque la lista difiere del conjunto publicado en 3.102 fotografías y el entrenamiento en GPU no es
determinista bit a bit,
son esperables diferencias de décimas de punto en macro-F1. Lo que debe mantenerse es el orden de las condiciones y el
signo de las diferencias con la condición A.

Cada paso también puede ejecutarse a mano (`python 01_extraer.py`, `bash historial/correr_experimentos.sh`, …).

---

## 7. Regenerar tablas, figuras y estadística sin imágenes

Los pasos 02, 04, 07, 08 y 14 solo necesitan los CSV de `resultados/`. Para que trabajen sobre los resultados
publicados, use `ECO_CONFIG`:

```bash
ECO_CONFIG=config_articulo.json python 04_resumir.py
ECO_CONFIG=config_articulo.json python 07_figuras.py --modelo mobilenet_v3_large --idioma es
ECO_CONFIG=config_articulo.json python 14_estadistica_revision.py
```

(En PowerShell de Windows: `$env:ECO_CONFIG="config_articulo.json"` antes de la orden.) Esto reescribe los archivos de
`resultados/` con los mismos valores; `git diff` muestra cualquier cambio. `historial/Fase1_resultados.ipynb` muestra las tablas
y figuras sin recalcular nada.

---

## 8. Configuración (`config.json`)

| Clave | Significado (valor usado en el artículo) |
|---|---|
| `raw_root` | carpeta de las fotografías originales (`originales`) |
| `manifiesto`, `seleccion_csv` | lista de imágenes y de especies (`datos/imagenes.csv`, `datos/especies.csv`) |
| `data_out` | imágenes procesadas y pesos de los modelos (`replica/datos_procesados`) |
| `resultados` | tablas y figuras (`replica/resultados`; `resultados` en `config_articulo.json`) |
| `yolo` | YOLOv8m, clase 14 de COCO (ave), 640 px, confianza de detección 0,10 |
| `recorte`, `completa` | margen del recorte 10 %, imágenes guardadas a ≤ 512 px, medidas sobre un recorte de 256 px |
| `filtros` | confianza del ave ≥ 0,25, área de la caja ≥ 1,5 %, nitidez ≥ 60, brillo p90 ≥ 70 (≥ 45 si la confianza es ≥ 0,70), duplicados: Hamming ≤ 10 (foto) / ≤ 6 (recorte), grupos de partición ≤ 12 |
| `split` | 70 / 15 / 15, semilla 42 |
| `entrenamiento` | 224 px, lote 64, 30 épocas, paciencia 8, AdamW lr 3e-4, weight decay 0,05, label smoothing 0,1, 2 épocas de calentamiento, los pasos de la condición A para todas |

Las rutas relativas lo son respecto a la carpeta del repositorio; también sirven rutas absolutas (p. ej. un disco de
WSL). Cada corrida guarda una copia de la configuración que usó. Cambiar un umbral de filtrado solo exige repetir
desde el paso 02.

---

## 9. Aplicación gráfica

`app/app.py` ofrece los pasos de curación (medir, filtrar, revisar, exportar) en una interfaz web, en español e inglés,
en su propio equipo (sus imágenes no se suben a ningún sitio). Usa las mismas funciones que `01_extraer.py` y
`02_filtrar_dividir.py`. No entrena modelos.

- **Windows:** doble clic en `iniciar_app.bat`. **Linux / macOS / WSL:** `bash iniciar_app.sh`.
- La primera vez crea un entorno propio e instala lo necesario (varios minutos, 3–6 GB, requiere internet); luego se
  abre en <http://localhost:8501>.
- **GPU (opcional):** solo hace falta el controlador de NVIDIA actualizado. Si la barra lateral indica «Sin GPU» y el
  equipo tiene una tarjeta NVIDIA, cierre la aplicación y ejecute `app\activar_gpu.bat` una vez.

Detalles: [docs/APP.md](docs/APP.md).

---

## 10. Lo que no está en el repositorio

| No incluido | Por qué / de dónde sale |
|---|---|
| Fotografías originales (`originales/`) | derechos de terceros; se obtienen con los pasos 00a–00d |
| Imágenes procesadas (fotos completas de 512 px y recortes) y hojas de contacto | derivadas de fotografías de terceros; las regenera el paso 01 |
| Pesos de *sus* modelos | el entrenamiento (`replicar.py`) los escribe en `replica/datos_procesados/`; los pesos publicados están en `modelos/` |
| Su réplica (`replica/`) | se produce en su equipo |

---

## 11. Autores, artículo, financiación, licencia y cita

**Autores**
- Oscar Augusto Diaz Triana — Universidad Cooperativa de Colombia, Ibagué, Colombia (oscar.diaz@campusucc.edu.co)
- Fernando Gutierrez Portela — Universidad Cooperativa de Colombia, Ibagué, Colombia
- Nelly Clavijo Bustos — Universidad Cooperativa de Colombia, Ibagué, Colombia
- Carlos Andres Diaz Santacruz — Universidad de Ibagué, Ibagué, Colombia
- Carlos Giovanny Hidalgo Suarez — Universidad de San Buenaventura, Cali, Colombia
- Carlos M. Paredes — Universidad de San Buenaventura, Cali, Colombia

**Artículo.** *Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a
Fine-Grained Classifier Learns.* Animals 2027, 17(1), 45. https://doi.org/10.3390/ani0004745623

**Financiación.** Comité de Investigaciones (CONADI) de la Universidad Cooperativa de Colombia, proyecto ID3636, «Desarrollo de un sistema de clasificación
multiclase con redes neuronales convolucionales para la identificación de aves en Ibagué: fomentando la
sensibilización ambiental en escuelas municipales».

**Licencia.** Código: MIT (`LICENSE`). La lista de imágenes y los resultados son metadatos; las fotografías conservan
la licencia de sus autores (columna `licencia` de `datos/imagenes.csv`). El detector se usa a través del paquete
`ultralytics` (AGPL-3.0), que no se incluye.

**Cómo citar.** Si Eco-Curator le sirve en su trabajo, cite el artículo:

> Diaz Triana, O.A.; Gutierrez Portela, F.; Clavijo Bustos, N.; Diaz Santacruz, C.A.; Hidalgo Suarez, C.G.;
Paredes, C.M. Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a Fine-Grained
Classifier Learns. *Animals* **2027**, *17*(1), 45. https://doi.org/10.3390/ani0004745623

```bibtex
@article{diaztriana2027ecocurator,
  author  = {Diaz Triana, Oscar Augusto and Gutierrez Portela, Fernando and Clavijo Bustos, Nelly and Diaz Santacruz, Carlos Andres and Hidalgo Suarez, Carlos Giovanny and Paredes, Carlos M.},
  title   = {Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a Fine-Grained Classifier Learns},
  journal = {Animals},
  year    = {2027},
  volume  = {17},
  number  = {1},
  pages   = {45},
  doi     = {10.3390/ani0004745623}
}
```

Para citar el software, use el DOI de Zenodo https://doi.org/10.5281/zenodo.23165920 (todas las versiones) o
[CITATION.cff](CITATION.cff).

**Ayuda y colaboración.** Preguntas y problemas: abra un [issue](https://github.com/oscar1485/eco-curator_t/issues).
Buscamos fotografías de cámaras fijas para probar el método en campo. Si tiene, escriba a oscar.diaz@campusucc.edu.co.
