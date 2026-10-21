#!/usr/bin/env bash
# Experimentos de la revision interna del estudio (ampliacion antes de enviar el articulo). Reanudable: lo ya terminado se salta.
# Uso:  nohup bash historial/correr_revision.sh > corrida_revision.log 2>&1 &
set -u
cd "$(dirname "$0")/.."      # se ejecuta desde la carpeta principal del repositorio

# 1. Siete semillas mas (3-9) para MobileNetV3-Large en las cinco condiciones: 35 entrenamientos (~3,5 h en una RTX 4070 Laptop)
MODELOS=mobilenet_v3_large SEMILLAS="3 4 5 6 7 8 9" bash historial/correr_experimentos.sh

# 2. Enmascarado y Grad-CAM de MobileNetV3-Large con las diez semillas
python 06_explicabilidad.py --modelo mobilenet_v3_large --semillas 0 1 2 3 4 5 6 7 8 9

# 3. Control de area: cada modelo evaluado con las dos vistas (foto completa y recorte)
python 13_control_area.py

# 4. Comprobacion final de datos y versiones
python verificar_datos.py
echo "=== $(date '+%F %T') revision terminada"
