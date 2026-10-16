# Flujo de las imágenes: cómo se generó cada versión y dónde se usó

Este documento sigue **una fotografía** desde que se descarga hasta que entra en una red neuronal, y dice qué
versión de la imagen usa cada experimento. Todas las cifras salen de `resultados/` (`manifiesto.csv`, `splits.csv`,
`resumen_filtros.csv`, `resumen_condiciones.csv`, `listas/resumen_listas.csv`, `verificacion_datos.log`).

## 1. Las cuatro versiones de una imagen

| Versión | Qué es | Tamaño | Dónde está | Quién la genera | Cuántas |
|---|---|---|---|---|---|
| **Original** | Fotografía tal como se descargó (sin modificar) | variable | `raw_root/<ESPECIE>/<archivo>` | en el estudio, la colección ya descargada; para replicarlo, `00b_descargar_inaturalist.py` y `00c_macaulay.py` (ver la nota al final); `00d_verificar_dataset.py` la verifica | 13.353 |
| **Completa reducida** | El original con el lado mayor ≤ 512 px, sin deformar (interpolación INTER_AREA). No se recorta nada | ≤ 512 px | `data_out/completa/<ESPECIE>/<archivo>` | `01_extraer.py` | 13.353 |
| **Recorte** | Caja del ave detectada por YOLOv8m (la de mayor confianza), convertida en cuadrado con un margen del 10 % sobre su lado mayor y con el lado ≤ 512 px; si el cuadrado se sale de la foto, el borde se completa por reflejo (columna `relleno`: 1.182 de los 12.989 recortes, 9,1 %) | ≤ 512 px, cuadrado | `data_out/recorte/<ESPECIE>/<archivo>` | `01_extraer.py` | 12.989 (las demás no tienen caja válida) |
| **Entrada a la red** | La completa o el recorte llevados a 224 × 224 y normalizados. **No se guarda en disco**, se calcula al cargar cada imagen | 224 × 224 | memoria | `03_entrenar.py` (`transformaciones`) | — |

Existe además una quinta imagen interna, el recorte a 256 × 256, que **solo se usa para medir** nitidez y brillo y se descarta.

`raw_root` es `originales/` y `data_out` es `replica/datos_procesados/` en la configuración por defecto (`config.json`) (rutas relativas a la carpeta del proyecto; en el estudio se usaron `/home/aves/datasets_shared/aves_tolima/raw` y `/home/aves/aves_fase1`).

## 2. De la descarga a la partición (qué se hace y qué se decide en cada paso)

```
 DESCARGA                01_extraer.py                         02_filtrar_dividir.py
 13.353 originales  -->  YOLOv8m detecta el ave           -->  filtros de calidad (umbrales en config.json)
 (19 especies)           guarda completa (≤512) y recorte      casi-duplicados agrupados (pHash)
                         MIDE: nitidez, brillo, pHash          partición 70/15/15 por GRUPO de duplicados
                         NO descarta nada                      define las condiciones A-E
                         -> manifiesto.csv                     -> splits.csv, resumen_*.csv, diagnostico.json
                                                               (08_exportar_datasets.py -> listas/)
```

**Qué descarta el paso 02** (de 13.353 fotos; ver `resumen_filtros.csv`):

| Causa | Fotos | Criterio (columna de `splits.csv`) |
|---|---|---|
| Sin ave | 556 | no hay recorte o la confianza de YOLO es < 0,25 (`con_ave`) |
| Ave muy pequeña | 364 | la caja ocupa < 1,5 % de la foto (`area_ratio`) |
| Borrosa | 319 | nitidez < 60; es la varianza del Laplaciano del recorte llevado a 256 × 256 en grises |
| Oscura | 18 | percentil 90 del brillo dentro de la caja del ave < 70; el umbral baja a 45 si la confianza de YOLO es ≥ 0,70, y así se rescatan 49 aves de plumaje oscuro (`rescatada_melanica`) |
| Casi duplicada | 1.379 | dentro de la especie, pHash de la foto con distancia de Hamming ≤ 10, o pHash del recorte con distancia ≤ 6, forman un grupo; se conserva la más nítida de las que pasan los filtros y las demás se descartan |
| **Aceptadas (curada)** | **10.717** | 80,3 % |

**Partición.** 70 / 15 / 15 con semilla 42, repartida **por grupo de duplicados** (aquí con un umbral más laxo, Hamming ≤ 12, porque una falsa unión no cuesta nada y una ráfaga partida sí): una ráfaga de fotos casi iguales
cae entera en entrenamiento, o entera en validación, o entera en prueba. Resultado: 9.593 entrenamiento, 1.886 validación,
1.874 prueba (`particion` en `splits.csv`). Las particiones se hacen una vez y son las mismas para todas las condiciones.

**Dos conjuntos de prueba**, comunes a todas las condiciones:
- `test_completo`: las 1.874 fotos de la partición de prueba, sin filtrar.
- `test_limpio`: las 1.702 que además pasan los filtros de calidad.

## 3. Qué imágenes usa cada condición del experimento principal

Las condiciones no son carpetas: son filtros sobre `splits.csv` (columnas `con_ave`, `curada`, `control_D`).
`08_exportar_datasets.py` las convierte en listas (`resultados/listas/`) o en carpetas.

| Condición | Versión de imagen | Qué fotos entran | Entrenamiento | Validación | Prueba |
|---|---|---|---|---|---|
| A. Cruda completa | completa | todas | 9.593 | 1.886 | 1.702 / 1.874 |
| B. Recorte | recorte | las que tienen ave detectada | 9.195 | 1.799 | 1.702 / 1.874 |
| C. Curada (Eco-Curator) | recorte | las aceptadas por los filtros | 7.327 | 1.688 | 1.702 / 1.874 |
| D. Control aleatorio | recorte | submuestra aleatoria de B del mismo tamaño que C | 7.327 | 1.688 | 1.702 / 1.874 |
| E. Filtrada completa | completa | las aceptadas, sin recortar | 7.327 | 1.688 | 1.702 / 1.874 |

La validación se usa para elegir la mejor época (macro-F1 de validación, parada temprana con paciencia 8); la prueba no interviene en ninguna decisión.
Todas las condiciones reciben el **mismo número de pasos de optimización** (los de la condición A), aunque tengan distinto
número de imágenes. Se entrenan 3 arquitecturas × 3 semillas × 5 condiciones = 45 corridas, más 7 semillas adicionales
de MobileNetV3-Large (revisión por pares): 80 corridas en total, 10 semillas para MobileNetV3-Large.

## 4. Cómo llega la imagen a la red (el redimensionado a la arquitectura)

Entrada de las tres arquitecturas (MobileNetV3-Large, EfficientNet-B0, ConvNeXt-Tiny): **224 × 224 píxeles**, RGB,
normalizada con la media y la desviación de ImageNet.

| Fase | Foto completa | Recorte |
|---|---|---|
| Entrenamiento | recorte aleatorio de 224 (escala 0,5–1,0; relación 0,8–1,25) + volteo horizontal + variación de color 0,2 | igual |
| Validación y prueba | redimensionar el lado corto a 256 y recortar el centro de 224 × 224 (protocolo estándar de ImageNet) | redimensionar entero a 224 × 224 (el recorte ya es cuadrado y trae su margen) |

Consecuencia: en la foto completa el recorte central puede cortar parte del ave si estaba cerca de un borde. En el recorte no.

## 5. Dónde se usa cada versión después

| Paso | Versión de imagen que lee | Para qué |
|---|---|---|
| `03_entrenar.py` | completa o recorte, según la condición | entrenar y evaluar las 80 corridas |
| `05_hojas_contacto.py` | completa y recorte | hojas de contacto para inspección visual |
| `06_explicabilidad.py` | completa, recorte y la caja del manifiesto | prueba de enmascarado (original / solo ave / solo fondo) y Grad-CAM dentro de la caja |
| `09_figuras_ejemplos.py` | originales de iNaturalist con licencia abierta | figuras de ejemplo del artículo |
| `10_prueba_fuentes.py` | completa y recorte de 6 especies | entrenar solo con Macaulay y evaluar en Macaulay y en iNaturalist (33 corridas) |
| `11_evaluar_con_recortes.py` | recorte | evaluar los 33 modelos con el ave enmarcada (uso previsto) |
| `12_explicabilidad_fuentes.py` | completa, recorte y caja | enmascarado y Grad-CAM entre fuentes |
| `13_control_area.py` | completa y recorte, ambas para cada modelo, y la caja | control de área: cada modelo de las 80 corridas evaluado con las dos vistas, para comparar «solo fondo» con el mismo fondo disponible |
| `14_estadistica_revision.py` | ninguna (lee las predicciones guardadas) | intervalos de confianza, McNemar y demás estadística de la revisión |

### Prueba entre fuentes (6 especies, 5.525 fotos)

| Origen | Fotos | Con ave | Uso |
|---|---|---|---|
| Macaulay | 4.296 | 4.130 | entrenamiento 2.856 (curadas 2.400), validación 638 (600), prueba misma fuente 636 (596) |
| iNaturalist | 1.229 | 1.168 | prueba otra fuente: 799 (568 curadas), tras retirar 369 casi duplicadas de fotos de Macaulay |

## 6. Cómo reproducir cada etapa

| Si quiere repetir… | Necesita | Orden |
|---|---|---|
| Solo tablas, figuras y estadística | los CSV de `resultados/` | `04_resumir.py`, `07_figuras.py`, `14_estadistica_revision.py` (con `ECO_CONFIG=config_articulo.json`) |
| Enmascarado, Grad-CAM, control de área y prueba entre fuentes sin reentrenar | los pesos de `modelos/` y las imágenes procesadas (pasos 00a–01) | `06`, `13`, `11`, `12` con `config_articulo.json` |
| Cambiar umbrales de filtrado o la partición | `manifiesto.csv` | `02_filtrar_dividir.py` → `08_exportar_datasets.py` |
| Todo, desde las fotografías | los 13.353 originales | `python replicar.py` (o a mano: `01` → `02` → `08` → `03` → `04` → `06` → `13` → `10`, `11`, `12` → `14` → `07` → `16`) |
| Obtener los originales | `datos/imagenes.csv` | `00a_preparar_dataset.py` → `00b_descargar_inaturalist.py` → `00c_macaulay.py` (solicitud e importación) → `00d_verificar_dataset.py` |
| Comprobar que todo está | — | `verificar_datos.py` |

Las fotografías pertenecen a sus autores. Para la evaluación del artículo se puede entregar un paquete de acceso
restringido (`15_empaquetar_revision.py`) con las versiones completa reducida y recorte, las listas y las sumas SHA-256; no se publica.

La lista `datos/imagenes.csv` coincide con la del estudio en 10.251 fotografías; las otras 3.102 (de Macaulay Library,
sin número de catálogo ni autor recuperables en el estudio) se reemplazaron por otras de la misma especie. Las cifras
de este documento son las del estudio publicado.
