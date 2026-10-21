# Eco-Curator: aplicación gráfica / graphical application

*English below.*

## Español

Interfaz para curar un conjunto de imágenes sin escribir código. Hace solo el preprocesamiento
(detección y recorte del sujeto, filtros de calidad, eliminación de casi-duplicados y partición
entrenamiento/validación/prueba); no entrena modelos. Usa las mismas funciones que los scripts
`01_extraer.py` y `02_filtrar_dividir.py`, de modo que el resultado es el mismo.

### Cómo abrirla

| Sistema | Qué hacer |
|---|---|
| Windows | Doble clic en `iniciar_app.bat` |
| Linux, macOS, WSL | `bash iniciar_app.sh` |
| Entorno propio (conda, etc.) | `pip install -r app/requirements_app.txt` y luego `streamlit run app/app.py` (desde la carpeta principal) |

Requiere Python 3.10 o superior. Si no lo tiene, descárguelo de <https://www.python.org/downloads/>
y, en Windows, marque **«Add python.exe to PATH»** en la primera pantalla del instalador.

La primera vez instala las dependencias (varios minutos, unos 3–6 GB, requiere internet). Después se
abre en el navegador en `http://localhost:8501`. El idioma se cambia en la barra lateral.

**GPU.** Funciona directamente en Windows: no hace falta WSL ni instalar CUDA aparte, solo el controlador
de NVIDIA actualizado (<https://www.nvidia.com/drivers>). La barra lateral indica si se está usando la GPU. Si dice «Sin GPU» en un equipo Windows con
tarjeta NVIDIA, cierre la aplicación y ejecute `app\activar_gpu.bat` una vez. Como referencia, en un
portátil sin GPU el paso de medir procesa cerca de 1,6 imágenes por segundo (480 imágenes en 5 minutos);
con GPU, decenas por segundo.

### Pasos

1. **Datos.** Elija la carpeta de imágenes (una subcarpeta por clase) o suba un `.zip`.
2. **Medir.** Detecta el sujeto, guarda el recorte y anota las medidas de cada foto. Es el único paso
   lento; se puede interrumpir y continúa donde quedó.
3. **Filtros.** Ajuste los umbrales y vea al instante cuántas fotos pasan. «Aplicar» busca duplicados
   y hace la partición.
4. **Revisar.** Ejemplos de cada causa de rechazo, para comprobar que no se descartan fotos buenas.
5. **Exportar.** Copia las fotos aceptadas a `train/`, `val/`, `test/` con una carpeta por clase,
   junto con el manifiesto y la configuración usada.

### Notas

- **Tiempos.** Pueden diferir de los de los scripts: la aplicación lee las fotos en un solo proceso y
  muchos equipos no tienen GPU. Con GPU el paso 2 procesa decenas de imágenes por segundo; sin GPU,
  unas pocas. Para conjuntos muy grandes convienen los scripts.
- **Uso local o en servidor.** Se recomienda el uso local: las imágenes no salen de su equipo y no hay
  límite de tamaño. La opción de subir un `.zip` permite instalarla en un servidor para demostraciones
  con conjuntos pequeños; ahí el límite lo ponen la memoria, el disco y la falta de GPU del servidor.
- **Sujeto.** El flujo se evaluó con aves. El detector reconoce además algunos mamíferos (gato, perro,
  caballo, oveja, vaca, elefante, oso, cebra, jirafa), sin validación. No sirve para insectos ni plantas.

## English

Interface to curate an image dataset without writing code. It only does preprocessing (subject
detection and cropping, quality filters, near-duplicate removal and train/validation/test split); it
does not train models. It calls the same functions as the `01_extraer.py` and `02_filtrar_dividir.py`
scripts, so the result is the same.

### How to open it

| System | What to do |
|---|---|
| Windows | Double-click `iniciar_app.bat` |
| Linux, macOS, WSL | `bash iniciar_app.sh` |
| Your own environment (conda, etc.) | `pip install -r app/requirements_app.txt` then `streamlit run app/app.py` (from the main folder) |

Requires Python 3.10 or later. If you do not have it, download it from
<https://www.python.org/downloads/> and, on Windows, tick **“Add python.exe to PATH”** on the first
screen of the installer.

The first run installs the dependencies (several minutes, about 3–6 GB, internet required). It then
opens in the browser at `http://localhost:8501`. The language is changed in the sidebar.

**GPU.** It works directly on Windows: WSL is not needed and neither is installing CUDA separately, only an
up-to-date NVIDIA driver (<https://www.nvidia.com/drivers>). The sidebar shows whether the GPU is being used. If it says “No GPU” on a Windows machine
with an NVIDIA card, close the application and run `app\activar_gpu.bat` once. For reference, on a laptop
without GPU the measuring step processes about 1.6 images per second (480 images in 5 minutes); with a
GPU, tens per second.

### Steps

1. **Data.** Choose the image folder (one subfolder per class) or upload a `.zip`.
2. **Measure.** Detects the subject, saves the crop and records the measurements of every photo. It is
   the only slow step; it can be interrupted and resumes where it stopped.
3. **Filters.** Adjust the thresholds and see at once how many photos pass. “Apply” finds duplicates
   and makes the split.
4. **Review.** Examples of each rejection cause, to check that good photos are not being discarded.
5. **Export.** Copies the accepted photos to `train/`, `val/`, `test/` with one folder per class,
   together with the manifest and the configuration used.

### Notes

- **Times.** They may differ from those of the scripts: the application reads photos in a single
  process and many machines have no GPU. With a GPU, step 2 processes tens of images per second;
  without one, a few. For very large datasets the scripts are preferable.
- **Local or server use.** Local use is recommended: images never leave your machine and there is no
  size limit. The `.zip` upload option allows installing it on a server for demonstrations with small
  datasets; there the limit is set by the server's memory, disk and lack of GPU.
- **Subject.** The pipeline was evaluated on birds. The detector also recognizes some mammals (cat,
  dog, horse, sheep, cow, elephant, bear, zebra, giraffe), not validated. It does not work for insects
  or plants.
