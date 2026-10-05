@echo off
rem Eco-Curator: si la aplicacion indica "Sin GPU" y el equipo tiene una tarjeta NVIDIA, ejecute este archivo
rem una vez (con la aplicacion cerrada). Reinstala PyTorch con soporte de GPU.
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
  echo Primero ejecute iniciar_app.bat una vez.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
pip uninstall -y torch torchvision
call instalar_torch_gpu.cmd
python -c "import torch; print('GPU disponible:', torch.cuda.is_available(), '| PyTorch', torch.__version__)"
pause
