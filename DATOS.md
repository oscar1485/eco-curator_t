# Datos de cada paso

Rutas por defecto (`config.json`): fotografias originales en `raw_root`, imagenes procesadas y pesos en `data_out`,
resultados en `resultados/`. Para comprobar que todo esta en su sitio: `python verificar_datos.py`
(escribe `resultados/verificacion_datos.json` y `.log`, con las versiones de las librerias).

| Paso | Lee | Escribe | Aprox. | En este repositorio |
|---|---|---|---|---|
| `00b_reconstruir_dataset.py` | `manifiesto.csv` y `raw_root` | `resultados/inventario_raw.csv`, `macaulay_para_descargar.csv`, `reconstruccion_inat.csv` | minutos | Si (sin fotos) |
| `00c_extraer_clases.py` | `resultados/splits.csv` y `raw_root` | carpeta `clases_entrenamiento/<ESPECIE>/` (o `<particion>/<ESPECIE>/`) y `lista_extraida.csv` | minutos | No (fotos de terceros) |
| `00d_empaquetar.py` | `splits.csv`, `data_out`, tablas de `resultados/` | paquete para revision con `SHA256SUMS.txt` y `paquete.csv` | minutos | No (acceso restringido) |
| `01_extraer.py` | Fotografias originales (`raw_root/<ESPECIE>/ml_*.jpg`, `inat_*.jpg`) | `data_out/completa`, `data_out/recorte`, `resultados/manifiesto.csv` | 13.353 fotos; 285 s con GPU | Solo el manifiesto |
| `02_filtrar_dividir.py` | `manifiesto.csv` | `splits.csv`, `listas/`, `diagnostico.json` | segundos | Si |
| `03_entrenar.py` | `splits.csv` + imagenes de `data_out` | `data_out/modelos/*.pt`, `resultados/entrenamientos/` (45 corridas) | 8,3 h en total (suma de las 45 corridas, RTX 4070 Laptop) | Metricas, no los pesos |
| `04_resumir.py`, `07_figuras.py` | `resultados/entrenamientos/` y `explicabilidad/` | tablas y figuras | segundos | Si |
| `06_explicabilidad.py` | Pesos de `data_out/modelos` + imagenes | `resultados/explicabilidad/` | minutos | Tablas |
| `09_figuras_ejemplos.py` | Fotografias originales de iNaturalist y consulta de licencias (internet) | `resultados/figuras*/`, `creditos_figuras_ejemplos.csv` | minutos | Figuras con licencia abierta |
| `10_prueba_fuentes.py` | `splits.csv` + imagenes de `data_out` | `data_out/modelos_fuentes/*.pt`, `resultados/prueba_fuentes/` (33 corridas) | 2,0 h en total (suma de las 33 corridas) | Metricas, no los pesos |
| `13_control_area.py` | Pesos de `data_out/modelos` + imagenes | `explicabilidad/control_area_*.csv(.gz)` | minutos | Si |
| `14_estadistica_revision.py` | Predicciones guardadas en `resultados/` | `resultados/revision/` (tablas S1-S8) | 1 minuto | Si |
| `11_evaluar_con_recortes.py` | Pesos de `modelos_fuentes` + `prueba_fuentes/seleccion.csv` | `evaluacion_recortes_*.csv`, `resumen_completo.csv` | minutos | Si |
| `12_explicabilidad_fuentes.py` | Igual que el 11 | `explicabilidad_fuentes_*.csv` | minutos | Si |

## Versiones de cada imagen

Cómo se genera cada versión (original, completa reducida, recorte, entrada de 224 × 224), dónde queda en disco, qué descarta cada filtro y qué imágenes usa cada condición: ver **`FLUJO_DE_IMAGENES.md`**.

## Fotografias

Las fotografias pertenecen a sus autores y no se redistribuyen. Los nombres de 9.985 archivos contienen el identificador de origen (los 3.368 restantes de Macaulay Library, de *Grallaria milleri*, *Oxypogon stuebelii* y *Capito hypoleucus*, se guardaron como `ESPECIE-N.jpg`, sin identificador en los nombres ni en los metadatos; solo pueden comprobarse con la huella `phash_global`):

- `ml_<N>.jpg`: fotografia de Macaulay Library, `https://macaulaylibrary.org/asset/<N>`. Se descargan manualmente desde esa pagina.
- `inat_<N>.jpg`: observacion de iNaturalist, `https://www.inaturalist.org/observations/<N>`.

`resultados/splits.csv` lista las 13.353 fotografias con su especie, medidas, decision del curador y particion. Puede
reconstruirse la carpeta `raw_root` colocando cada fotografia en `raw_root/<ESPECIE>/<archivo>`; las huellas perceptuales
`phash_global` del manifiesto permiten comprobar que la fotografia descargada es la misma (distancia de Hamming cercana a 0).

Los pasos 02, 04, 07, 11 y 12 pueden repetirse solo con los archivos del repositorio, sin las fotografias,
siempre que existan los CSV de `resultados/`.
