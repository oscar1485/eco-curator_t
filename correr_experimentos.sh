#!/usr/bin/env bash
# Lanza toda la linea base: condiciones x modelos x semillas. Es reanudable: salta lo ya terminado.
# Uso:  bash correr_experimentos.sh            (o:  nohup bash correr_experimentos.sh > corrida.log 2>&1 &)
set -u
cd "$(dirname "$0")"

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
