# Datos de cada paso

Rutas por defecto (`config.json`, relativas a la carpeta del proyecto): fotografias originales en `originales/`
(`raw_root`), imagenes procesadas y pesos en `replica/datos_procesados/` (`data_out`), tablas y figuras en
`replica/resultados/`. Los resultados publicados estan en `resultados/` (`config_articulo.json` apunta alli).
`python replicar.py` ejecuta todos los pasos en orden. Los pesos de los 113 modelos publicados estan en `modelos/` (Git LFS; catalogo y sumas SHA-256 en `modelos/`).
Para comprobar que todo esta en su sitio: `python verificar_datos.py`
(escribe `resultados/verificacion_datos.json` y `.log`, con las versiones de las librerias).

| Paso | Lee | Escribe | Aprox. | En este repositorio |
|---|---|---|---|---|
| `00a_preparar_dataset.py` | `datos/imagenes.csv` | carpetas `originales/<ESPECIE>/` | segundos | Si |
| `00b_descargar_inaturalist.py` | `datos/imagenes.csv` (iNaturalist) | `originales/<ESPECIE>/inat_*.jpg`, `resultados/descarga_inaturalist.csv` | ~10 min (8 hilos) | Si (sin fotos) |
| `00c_macaulay.py` | `datos/imagenes.csv` (Macaulay Library) y los archivos que envie Macaulay Library | `resultados/solicitud_macaulay/` (catalogo y texto), `originales/<ESPECIE>/ml_*.jpg`, `resultados/macaulay_importacion.csv` | minutos + tiempo de respuesta de Macaulay Library | Si (sin fotos) |
| `00d_verificar_dataset.py` | `datos/imagenes.csv` y `originales/` | `resultados/verificacion_dataset.csv` | minutos | Si |
| `01_extraer.py` | Fotografias originales (`raw_root/<ESPECIE>/ml_*.jpg`, `inat_*.jpg`) | `data_out/completa`, `data_out/recorte`, `resultados/manifiesto.csv` | 13.353 fotos; 285 s con GPU | Solo el manifiesto |
| `02_filtrar_dividir.py` | `manifiesto.csv` | `splits.csv`, `resumen_filtros.csv`, `resumen_condiciones.csv`, `pares_duplicados.csv`, `diagnostico.json` | segundos | Si |
| `08_exportar_datasets.py` | `splits.csv` | `listas/` (y, con opcion, carpetas por condicion) | segundos | Si |
| `03_entrenar.py` | `splits.csv` + imagenes de `data_out` | pesos en `data_out/modelos/*.pt`, `resultados/entrenamientos/` (80 corridas: semillas 0-2 de las tres arquitecturas y 3-9 de MobileNetV3-Large) | 12,4 h en total (suma de las 80 corridas, RTX 4070 Laptop) | Metricas, predicciones y pesos (`modelos/principal/`, Git LFS) |
| `04_resumir.py`, `07_figuras.py` | `resultados/entrenamientos/` y `explicabilidad/` | tablas y figuras | segundos | Si |
| `06_explicabilidad.py` | Pesos (`modelos/principal/` con `config_articulo.json`) + imagenes procesadas | `resultados/explicabilidad/` | minutos | Tablas (los paneles Grad-CAM no: muestran fotos de terceros) |
| `09_figuras_ejemplos.py` | Fotografias originales de iNaturalist y consulta de licencias (internet) | `resultados/figuras*/`, `creditos_figuras_ejemplos.csv` | minutos | Figuras con licencia abierta |
| `10_prueba_fuentes.py` | `splits.csv` + imagenes de `data_out` | pesos en `data_out/modelos_fuentes/*.pt`, `resultados/prueba_fuentes/` (33 corridas) | 2,0 h en total (suma de las 33 corridas) | Metricas, predicciones y pesos (`modelos/fuentes/`, Git LFS) |
| `13_control_area.py` | Pesos (`modelos/principal/`) + imagenes procesadas | `explicabilidad/control_area_por_corrida.csv`, `control_area_predicciones.csv.gz` | minutos | Si |
| `15_empaquetar_revision.py` | `splits.csv`, `data_out`, tablas de `resultados/` | paquete para revision con `SHA256SUMS.txt` y `paquete.csv` | minutos | No (acceso restringido) |
| `16_comparar_con_articulo.py` | `resultados/` (publicados) y los de la replica | `comparacion_con_articulo.csv`, `comparacion_filtros.csv`, `comparacion_fuentes.csv` | segundos | Si |
| `14_estadistica_revision.py` | Predicciones guardadas en `resultados/` (todas las semillas disponibles) | `resultados/revision/` (tablas S1-S9, incluido `control_area_pruebas.csv`) | 2 minutos | Si |
| `11_evaluar_con_recortes.py` | Pesos (`modelos/fuentes/`) + `prueba_fuentes/seleccion.csv` | `evaluacion_recortes_*.csv`, `resumen_completo.csv` | minutos | Si |
| `12_explicabilidad_fuentes.py` | Igual que el 11 | `explicabilidad_fuentes_*.csv` | minutos | Si |

## Versiones de cada imagen

Cómo se genera cada versión (original, completa reducida, recorte, entrada de 224 × 224), dónde queda en disco, qué descarta cada filtro y qué imágenes usa cada condición: ver **`FLUJO_DE_IMAGENES.md`**.

## Fotografias

Las fotografias pertenecen a sus autores y no se redistribuyen. `datos/imagenes.csv` lista las 13.353 con su numero
de origen, autor, licencia, atribucion y huella perceptual (`phash_global`):

- `inat_<N>.jpg` (4.651): iNaturalist; `N` es un numero de observacion o de foto (columna `tipo_id`). Las descarga `00b_descargar_inaturalist.py`.
- `ml_<N>.jpg` (8.702): Macaulay Library, `https://macaulaylibrary.org/asset/<N>`. Se obtienen con la solicitud de `00c_macaulay.py`
  (Macaulay Library no permite descargarlas desde su web).

Cada archivo obtenido se acepta solo si su huella coincide con la de la lista (distancia de Hamming <= 6). Las 3.102
fotografias de reemplazo (columna `origen`) no tienen huella en la lista: se aceptan por numero de catalogo.

**Diferencia con el estudio publicado.** `resultados/manifiesto.csv` y `resultados/splits.csv` son los del articulo.
En el estudio, 3.102 fotografias de Macaulay Library no tenian numero de catalogo ni autor recuperables; en
`datos/imagenes.csv` se reemplazaron por otras de la misma especie tomadas de la exportacion de Macaulay Library.
Las otras 10.251 son las mismas del estudio (287 de ellas se obtienen ahora de iNaturalist, donde su autor publico la
misma fotografia). Al repetir el pipeline con esta lista, las cifras pueden diferir de las publicadas.

Los pasos 02, 04, 07, 11 y 12 pueden repetirse solo con los archivos del repositorio, sin las fotografias,
siempre que existan los CSV de `resultados/`.
