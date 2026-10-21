#!/usr/bin/env bash
# Lanza toda la linea base: condiciones x modelos x semillas. Es reanudable: salta lo ya terminado.
# Uso:  bash historial/correr_experimentos.sh   (o:  nohup bash historial/correr_experimentos.sh > corrida.log 2>&1 &)
# Es como se ejecutaron los entrenamientos del articulo; hoy replicar.py hace lo mismo en cualquier sistema.
set -u
cd "$(dirname "$0")/.."      # se ejecuta desde la carpeta principal del repositorio

MODELOS="${MODELOS:-mobilenet_v3_large efficientnet_b0 convnext_tiny}"
CONDICIONES="${CONDICIONES:-A_cruda_completa B_recorte C_curada D_control_aleatorio E_filtrada_completa}"
SEMILLAS="${SEMILLAS:-0 1 2}"

for modelo in $MODELOS; do
  for seed in $SEMILLAS; do
    for cond in $CONDICIONES; do
      echo "=== $(date '+%F %T')  $cond  $modelo  seed=$seed"
      python 03_entrenar.py --condicion "$cond" --modelo "$modelo" --seed "$seed" || echo "FALLO: $cond $modelo $seed"
    done
  done
done
python 04_resumir.py

# Prueba entre fuentes (opcional; MobileNetV3-Large con cinco semillas, las otras con tres)
if [ "${FUENTES:-0}" = "1" ]; then
  python 10_prueba_fuentes.py --modelos mobilenet_v3_large --semillas 0 1 2 3 4
  python 10_prueba_fuentes.py --modelos efficientnet_b0 convnext_tiny
  python 11_evaluar_con_recortes.py
  python 12_explicabilidad_fuentes.py
fi
