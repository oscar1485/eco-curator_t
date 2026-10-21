#!/usr/bin/env bash
# Eco-Curator: instala lo necesario la primera vez y abre la aplicacion en el navegador (Linux, macOS, WSL).
set -e
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null; then
  echo "No se encontro python3. Instale Python 3.10 o superior."; exit 1
fi
if [ ! -f .venv/bin/activate ]; then
  echo "Preparando el entorno por primera vez. Puede tardar varios minutos..."
  python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r app/requirements_app.txt
else
  . .venv/bin/activate
fi
streamlit run app/app.py
