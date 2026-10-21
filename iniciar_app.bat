@echo off
rem Eco-Curator: instala lo necesario la primera vez y abre la aplicacion en el navegador.
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo No se encontro Python. Instale Python 3.10 o superior desde https://www.python.org/downloads/
  echo y marque la casilla "Add python.exe to PATH" durante la instalacion.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\activate.bat" (
  echo Preparando el entorno por primera vez. Puede tardar varios minutos...
  python -m venv .venv
  call ".venv\Scripts\activate.bat"
  python -m pip install --upgrade pip
  call app\instalar_torch_gpu.cmd
  pip install -r app\requirements_app.txt
) else (
  call ".venv\Scripts\activate.bat"
)
streamlit run app\app.py
pause
