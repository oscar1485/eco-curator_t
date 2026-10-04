# Fase 1 — Eco-Curator por línea de comandos y línea base

Ejecutar en WSL, dentro del entorno de conda que tenga PyTorch con GPU y `ultralytics`:

```bash
cd /mnt/c/Users/diaz/Documents/aves_proyecto/fase1_ecocurator
python 00_verificar_entorno.py      # librerías, GPU, rutas, conteo por especie
python 01_extraer.py                # YOLO + recortes + medidas  -> resultados/manifiesto.csv   (reanudable)
python 02_filtrar_dividir.py        # filtros, duplicados, splits -> resultados/splits.csv      (segundos)
python 03_entrenar.py --condicion C_curada --modelo mobilenet_v3_large --seed 0 --prueba
bash correr_experimentos.sh         # todas las condiciones x modelos x semillas (reanudable)
python 04_resumir.py                # tabla final -> resultados/tabla_resultados.csv
```

- Las imágenes procesadas y los pesos van a `~/aves_fase1` (disco de WSL).
- Los manifiestos, splits y métricas van a `resultados/` (carpeta compartida).
- Todos los umbrales están en `config.json`. Cambiar un umbral solo exige repetir el paso 02.

## Condiciones
| Condición | Imágenes de entrenamiento | Lo que ve el modelo |
|---|---|---|
| A_cruda_completa | todas | foto completa |
| B_recorte | todas las que tienen ave detectada | recorte del ave |
| C_curada | las que pasan filtros, una por grupo de duplicados | recorte del ave |
| D_control_aleatorio | submuestra aleatoria de B del tamaño de C | recorte del ave |
| E_filtrada_completa | las mismas de C | foto completa |

Todas se evalúan sobre la misma partición de test, en dos versiones: `test_limpio` (solo imágenes
curadas) y `test_completo` (todas las de la partición). La partición se hace por grupo de
duplicados, así que ninguna ráfaga queda repartida entre entrenamiento y test.
