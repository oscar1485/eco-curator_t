@echo off
rem Instala PyTorch en el entorno activo. Primero averigua (sin descargar nada pesado) que version de CUDA
rem admite el controlador NVIDIA y que variante de PyTorch le corresponde; luego la descarga UNA sola vez.
set TORCH_VARIANTE=cpu
for /f %%T in ('python "%~dp0elegir_cuda.py"') do set TORCH_VARIANTE=%%T
if "%TORCH_VARIANTE%"=="cpu" goto cpu
echo.
echo Descargando PyTorch con GPU ^(%TORCH_VARIANTE%^). Pesa 2-3 GB; no cierre esta ventana.
pip install torch torchvision --index-url https://download.pytorch.org/whl/%TORCH_VARIANTE%
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if not errorlevel 1 (
  echo PyTorch con GPU instalado correctamente.
  goto fin
)
echo La GPU no quedo disponible con %TORCH_VARIANTE%. Se instalara la version para procesador.
pip uninstall -y torch torchvision
:cpu
pip install torch torchvision
:fin
