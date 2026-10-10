# Eco-Curator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23165920.svg)](https://doi.org/10.5281/zenodo.23165920)

Reproducible curation of citizen-science bird images and its effect on what a
fine-grained classifier learns. Code, configuration and per-image manifests for
the study on 19 bird species endemic to Colombia that occur in Tolima.

*Código, configuración y manifiestos del estudio. Instrucciones en español en [LEEME.md](LEEME.md).*

## What is here

| Path | Content |
|---|---|
| `00b_reconstruir_dataset.py` | Inventory of the original photographs, perceptual-hash check, list of Macaulay Library photographs to download and iNaturalist retrieval |
| `00c_extraer_clases.py` | Copies the originals of the 19 classes (optionally split in train/val/test) into one folder per class |
| `00d_empaquetar.py` | Review package (full and cropped images, lists, manifest, SHA-256 sums); restricted access, not published |
| `01_extraer.py` | Bird detection (YOLOv8m), crop and per-image measurements |
| `02_filtrar_dividir.py` | Filters, near-duplicate removal and leakage-free 70/15/15 split |
| `03_entrenar.py`, `correr_experimentos.sh` | Training of the five conditions (3 architectures × 3 seeds) |
| `04_resumir.py` | Result tables |
| `06_explicabilidad.py` | Masking test and Grad-CAM |
| `07_figuras.py` | Figures of the article |
| `08_exportar_datasets.py` | Image lists / folders for each condition |
| `09_figuras_ejemplos.py` | Example figures with openly licensed iNaturalist photographs (pipeline stages, rejection causes) and their credits |
| `10_prueba_fuentes.py` | Cross-source test: train on Macaulay Library, test on iNaturalist (near-duplicates across sources removed) |
| `11_evaluar_con_recortes.py` | Evaluates every model of the cross-source test on bird crops (framed input) |
| `12_explicabilidad_fuentes.py` | Masking test and Grad-CAM in the cross-source test |
| `13_control_area.py` | Peer-review control: every model evaluated with both views (full photo and crop), so the background available is identical across models in the masking test |
| `14_estadistica_revision.py` | Peer-review statistics from the stored predictions: bootstrap CIs, Holm-corrected McNemar, per-species luminance and cross-source analyses (writes `resultados/revision/`) |
| `correr_revision.sh` | Runs the peer-review experiments (7 extra MobileNetV3 seeds, masking with 10 seeds, area control) |
| `verificar_datos.py` | Checks which data each step needs is on disk and records the library versions |
| `FLUJO_DE_IMAGENES.md` | How each version of an image is generated (original, 512 px, crop, 224 × 224 input), what each filter discards and which images every condition uses |
| `DATOS.md` | What each step reads and writes, where it lives and whether it is in this repository |
| `requirements-lock.txt` | Library versions used for the article |
| `app.py`, `app_nucleo.py`, `app_textos.py` | Graphical application (Streamlit) for the curation steps |
| `config.json` | All thresholds and paths |
| `resultados/` | Manifests (`manifiesto.csv`, `splits.csv`), image lists per condition, metrics of the 45 runs and explainability tables |

## Graphical application (no programming needed)

`app.py` offers the curation steps (measure, filter, review, export) in a browser interface, in
Spanish and English. It runs on your own computer; your images are not uploaded anywhere.

### Install and open

1. **Install Python** (3.10 or later) if you do not have it: <https://www.python.org/downloads/>.
   On Windows, tick **“Add python.exe to PATH”** on the first screen of the installer.
2. **Download this repository**: green **Code** button → **Download ZIP**, then extract it
   (or `git clone`).
3. **Open the application**:
   - **Windows:** double-click `iniciar_app.bat`.
   - **Linux / macOS / WSL:** run `bash iniciar_app.sh` in a terminal inside the folder.

The first run creates a private environment in the folder and installs the dependencies (several
minutes, 3–6 GB, internet required). The application then opens in the browser at
<http://localhost:8501>. From the second time on it opens in a few seconds. To close it, close the
terminal window.

**GPU (optional).** With an NVIDIA GPU the measuring step is tens of times faster. It works directly
on Windows: WSL is not needed and neither is installing CUDA separately; only an up-to-date NVIDIA
driver (<https://www.nvidia.com/drivers>). The sidebar shows whether the GPU is being used. If it says
“No GPU” on a Windows machine that has one, close the application and double-click `activar_gpu.bat`
once.

More details in [APP.md](APP.md).

### Aplicación gráfica (sin programar)

1. **Instale Python** (3.10 o superior) si no lo tiene: <https://www.python.org/downloads/>.
   En Windows, marque **«Add python.exe to PATH»** en la primera pantalla del instalador.
2. **Descargue este repositorio**: botón verde **Code** → **Download ZIP** y descomprímalo.
3. **Abra la aplicación**: en Windows, doble clic en `iniciar_app.bat`; en Linux, macOS o WSL,
   `bash iniciar_app.sh`.

La primera vez instala lo necesario (varios minutos, 3–6 GB, requiere internet) y luego se abre en
el navegador en <http://localhost:8501>. Sus imágenes no salen de su equipo. 

**GPU (opcional).** Funciona directamente en Windows: no hace falta WSL ni instalar CUDA aparte, solo
tener actualizado el controlador de NVIDIA (<https://www.nvidia.com/drivers>). Si la barra lateral
indica «Sin GPU» y el equipo tiene una tarjeta NVIDIA, cierre la aplicación y ejecute
`activar_gpu.bat` una vez. Más detalles en [APP.md](APP.md).

## Data

Images come from the Macaulay Library and iNaturalist. They belong to their
authors and are **not redistributed** here. `resultados/splits.csv` lists every
image used (file name contains the Macaulay asset ID or the iNaturalist
observation ID), its measurements, the curation decision and its partition, so
the dataset can be rebuilt from the original sources.

## Reproduce

```bash
pip install -r requirements.txt        # install torch for your CUDA version first
python 00_verificar_entorno.py
python 01_extraer.py                   # needs the raw images; edit paths in config.json
python 02_filtrar_dividir.py
bash correr_experimentos.sh            # 45 training runs
python 04_resumir.py
python 06_explicabilidad.py --modelo mobilenet_v3_large
python 07_figuras.py --modelo mobilenet_v3_large --idioma en
python 10_prueba_fuentes.py --modelos mobilenet_v3_large efficientnet_b0 convnext_tiny   # cross-source test (MobileNetV3: --semillas 0 1 2 3 4)
python 11_evaluar_con_recortes.py
python 12_explicabilidad_fuentes.py
python verificar_datos.py              # which step has its data on disk
```

See [DATOS.md](DATOS.md) for what every step reads and writes. Exact library versions: `requirements-lock.txt`.

Steps 02, 04, 07 and 08 run from the published manifests without the images.

## Authors

- Oscar Augusto Díaz Triana — Universidad Cooperativa de Colombia, Ibagué, Colombia (oscar.diaz@campusucc.edu.co)
- Fernando Gutiérrez Portela — Universidad Cooperativa de Colombia, Ibagué, Colombia
- Carlos G. Hidalgo S. — Universidad de San Buenaventura, Cali, Colombia
- Carlos M. Paredes — Universidad de San Buenaventura, Cali, Colombia

## Article

*Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a
Fine-Grained Classifier Learns.* Manuscript in preparation.

## Funding

Universidad Cooperativa de Colombia, project INV3636, “Desarrollo de un sistema de clasificación
multiclase con redes neuronales convolucionales para la identificación de aves en Ibagué: fomentando
la sensibilización ambiental en escuelas municipales”.

## License

Code: MIT (see `LICENSE`). The detector is used through the `ultralytics` package (AGPL-3.0), which
is not included in this repository.

## How to cite

Díaz Triana, O.A.; Gutiérrez Portela, F.; Hidalgo S., C.G.; Paredes, C.M. Eco-Curator (v1.0.0), 2026.
https://doi.org/10.5281/zenodo.23165920

See also `CITATION.cff`. Source code: https://github.com/oscar1485/eco-curator_t
