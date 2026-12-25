# Eco-Curator

**Is your model recognising the animal, or the background?**

[![Article](https://img.shields.io/badge/Animals-10.3390%2Fani0004745623-blue)](https://doi.org/10.3390/ani0004745623)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23165920.svg)](https://doi.org/10.5281/zenodo.23165920)

Eco-Curator prepares wildlife photographs for training image classifiers, and tests what a classifier really looks at.

![Two birds shown as the full photograph, the crop, the bird alone and the background alone](resultados/figuras_en/fig05_etapas_enmascarado.png)

*Photographs from iNaturalist (CC0 and CC BY); credits in the article.*

We hid the bird in photographs of 19 species endemic to Colombia. Models trained on full photographs still named the
species in 37–45% of them; models trained on crops, in 18–26%. The difference was significant in two of three
architectures, and accuracy (98.0–99.2%) did not reveal it. [Read the article](https://doi.org/10.3390/ani0004745623).

*En español: [LEEME.md](LEEME.md).*

## How to use Eco-Curator

There are three ways to use it. All three run the same curation as the article, with the same thresholds, so they
give the same result.

| Way | Best for | How to start |
|---|---|---|
| Command line | thousands of photographs, automation, servers | `pip install eco-curator` |
| Python library | notebooks and scripts; testing your own classifier | `import eco_curator` |
| Graphical application | people who do not program; tuning thresholds by eye | `iniciar_app.bat` in this repository |

The command line and the library are the fastest: they have no interface to draw. On a computer without a GPU,
expect one or two photographs per second; with a GPU, tens per second. Your photographs stay on your computer.

### Install

```bash
pip install eco-curator
```

Python 3.9 or later. It installs PyTorch, Ultralytics (the YOLOv8 detector), OpenCV and pandas. For a GPU, install
PyTorch for your CUDA version first, following <https://pytorch.org/get-started/locally/>. The first run downloads
the detector (about 50 MB).

### Prepare your photographs

One subfolder per species. The folder names become the class names:

```
my_photos/
├── Piranga flava/
│   ├── 0001.jpg
│   └── ...
└── Butorides virescens/
    └── ...
```

A single folder of photographs, without subfolders, also works; it is treated as one class.

### 1. Command line

```bash
eco-curator curate my_photos --out curated
```

Eco-Curator finds the bird in each photograph, crops it, discards photographs where the bird is missing, too small,
blurry or too dark, groups near-duplicates (bursts of almost identical shots) and splits the rest 70 / 15 / 15 into
training, validation and test. Near-duplicates always stay in the same split, so the test set never contains a
copy of a training photograph.

It prints a table per species and writes:

| File | Content |
|---|---|
| `curated/dataset/` | accepted photographs, as `train/species/`, `val/species/`, `test/species/`, ready for any framework |
| `curated/decisions.csv` | one row per photograph: decision, split, detector confidence, box, sharpness, brightness and near-duplicate group |
| `curated/summary.csv` | photographs accepted and discarded per species, and the reason |
| `curated/settings.json` | detector, thresholds and split used, to report in a paper |
| `curated/work/` | crops and measurements, reused if you run again |

The `decision` column takes one of these values: `accepted`, `no_animal_found`, `too_small`, `blurry`, `too_dark` or
`near_duplicate`.

**Options**

| Option | Default | What it does |
|---|---|---|
| `--detector` | `yolov8m.pt` | detector used in the article; `yolov8n.pt` is about 3 times faster but misses more birds, so use it only for quick tests |
| `--view` | `crop` | export the crop of the bird (`crop`) or the full photograph (`full`) |
| `--min-confidence` | 0.25 | minimum detector confidence |
| `--min-area` | 0.015 | minimum size of the bird, as a fraction of the photograph (0.015 = 1.5 %) |
| `--min-sharpness` | 60 | minimum sharpness of the crop (variance of the Laplacian) |
| `--min-brightness` | 70 | minimum brightness on the bird (90th percentile, 0–255) |
| `--subject` | `bird` | see [Other animals](#other-animals) |

To try other thresholds, run the same command again with new values. The slow step (detection) is not repeated,
because the measurements in `curated/work/` are reused as long as the photographs and the detector are the same:

```bash
eco-curator curate my_photos --out curated --min-sharpness 40
```

To get the masked versions used in the article (original, bird only and background only):

```bash
eco-curator masks curated                 # test split (default)
eco-curator masks curated --split all     # every accepted photograph
```

They are written to `curated/masks/<split>/original/`, `animal_only/` and `background_only/`, with a `masks.csv` index.

### 2. Python library

The same functions can be called from a notebook or a script:

```python
import eco_curator

decisions = eco_curator.curate("my_photos", "curated")        # returns decisions.csv as a pandas DataFrame
print(decisions.attrs["summary"])                              # the summary table per species
print(decisions["decision"].value_counts())

# Same call with other thresholds and the full photograph instead of the crop
eco_curator.curate("my_photos", "curated_full", view="full",
                   thresholds={"min_sharpness": 40, "min_area": 0.01})

masks = eco_curator.make_masks("curated", split="test")      # DataFrame: variant, class, path, box_area
```

`thresholds` accepts `min_confidence`, `min_area`, `min_sharpness` and `min_brightness`. `curate` also accepts
`detector`, `subject` and `progress`, a function called as `progress(done, total, images_per_second)`.

### Test what your classifier looks at

This is the masking test of the article, and it works with any framework (PyTorch, TensorFlow, scikit-learn…). You
write a function that receives a list of image paths and returns a list of class names, in the same order:

```python
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
import eco_curator

classes = sorted(p.name for p in Path("curated/dataset/train").iterdir())
model = ...                                   # your trained model, in eval mode
prepare = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def my_model_predict(paths):
    with torch.no_grad():
        return [classes[model(prepare(Image.open(p).convert("RGB")).unsqueeze(0)).argmax(1).item()]
                for p in paths]

print(eco_curator.background_reliance(my_model_predict, "curated"))
```

The result looks like this (illustrative numbers):

```
{'original': 97.8, 'animal_only': 91.2, 'background_only': 41.0, 'most_common_class': 6.1, 'photographs': 270}
```

These are accuracies in %: on the original photographs, with only the bird visible, and with only the background
visible. `most_common_class` is what a model would get by always answering the most frequent species. If
`background_only` is well above that baseline, your model recognises the surroundings and not only the bird; in the
article this happened in 37–45 % of the photographs for models trained on full photographs, and in 18–26 % for models
trained on crops.

### 3. Graphical application

The same curation, in English and Spanish, in five steps: choose the folder, measure, adjust the thresholds while
seeing how many photographs pass, review examples of each reason for rejection, and export. It is not included in
`pip install`; download this repository and:

| System | What to do |
|---|---|
| Windows | double-click `iniciar_app.bat` |
| Linux, macOS, WSL | `bash iniciar_app.sh` |
| Your own environment | `pip install -r app/requirements_app.txt`, then `streamlit run app/app.py` |

It opens in the browser at `http://localhost:8501`. It does not run the masking test. Details in [section 9](#9-graphical-application) and the
[application guide](docs/APP.md).

## Other animals

The method was evaluated on birds. `--subject` (or `subject=` in Python) also accepts cat, dog, horse, sheep, cow,
elephant, bear, zebra and giraffe, which the detector knows but we have not validated. Check `decisions.csv` before
using those results. It does not work for insects or plants.

---

The rest of this guide explains how to replicate the study.

**Contents**
1. [The study in one page](#1-the-study-in-one-page)
2. [Repository map](#2-repository-map)
3. [The photographs (`datos/`)](#3-the-photographs-datos)
4. [The scripts, in the order they run](#4-the-scripts-in-the-order-they-run)
5. [Published results (`resultados/`) and how to read them](#5-published-results-resultados-and-how-to-read-them)
6. [Replicate the training](#6-replicate-the-training)
7. [Regenerate tables, figures and statistics without images](#7-regenerate-tables-figures-and-statistics-without-images)
8. [Configuration (`config.json`)](#8-configuration-configjson)
9. [Graphical application](#9-graphical-application)
10. [What is not in the repository](#10-what-is-not-in-the-repository)
11. [Authors, article, funding, licence and citation](#11-authors-article-funding-licence-and-citation)

---

## 1. The study in one page

**Question.** Does curating the images (detecting and cropping the bird, removing poor-quality photographs and
near-duplicates) change what a species classifier learns, and not only how accurate it is?

**Pipeline.** Each photograph goes through: YOLOv8m bird detection → square crop of the bird (10 % margin) →
measurements (sharpness, brightness, perceptual hash) → quality filters → near-duplicate grouping → 70 / 15 / 15
train / validation / test split made **by duplicate group**, so no burst of near-identical photographs is split
between training and test.

**Five training conditions** (the same test images for all of them):

| Condition | Training images | What the model sees |
|---|---|---|
| `A_cruda_completa` (raw, full photo) | all | full photo |
| `B_recorte` (crop) | all with a detected bird | bird crop |
| `C_curada` (Eco-Curator) | those that pass the filters, one per duplicate group | bird crop |
| `D_control_aleatorio` (random control) | random subsample of B with the size of C | bird crop |
| `E_filtrada_completa` (filtered, full photo) | the same as C | full photo |

D separates the effect of *which* images are removed from the effect of *how many*; E separates filtering from
cropping. Every condition receives the same number of optimisation steps as A.

**Models.** MobileNetV3-Large, EfficientNet-B0 and ConvNeXt-Tiny (ImageNet weights), 224 × 224 input, several seeds.

**Two test sets**, common to all conditions: `test_completo` (all 1,874 test photographs) and `test_limpio` (the
1,702 that pass the quality filters).

**Analyses.** Macro-F1 and accuracy; masking test (original / bird only / background only) and Grad-CAM inside the
bird box, to see whether the model uses the bird or the background; a cross-source test (train on Macaulay Library,
test on iNaturalist); bootstrap confidence intervals, McNemar tests with Holm correction.

A step-by-step account of every version of an image (original, 512 px, crop, 224 × 224) and of what each filter
discards is in [docs/FLUJO_DE_IMAGENES.md](docs/FLUJO_DE_IMAGENES.md) (Spanish).

---

## 2. Repository map

### The pipeline at a glance

```mermaid
flowchart LR
  A["<b>1 · Data</b><br/>00a–00d<br/>obtain and verify<br/>the photographs"] --> B["<b>2 · Curation</b><br/>01 detection, crop, measurements<br/>02 filters, duplicates,<br/>split, conditions A–E"]
  B --> C["<b>3 · Training</b><br/>03 train (80 models)<br/>04 summarize"]
  B --> E["<b>5 · Cross-source test</b><br/>10 train on Macaulay (33 models)<br/>11 evaluate on crops<br/>12 masking and Grad-CAM"]
  C --> D["<b>4 · What the model looks at</b><br/>06 masking and Grad-CAM<br/>13 area control"]
  D --> F["<b>6 · Statistics</b><br/>14 intervals, McNemar–Holm,<br/>scenarios"]
  E --> F
  F --> G["<b>7 · Article</b><br/>07, 09, 18, 19 figures<br/>17 tables S1–S12"]
```

| Stage | Scripts | What it leaves (in `resultados/` unless stated) |
|---|---|---|
| 1 · Data | `00a`–`00d`, `00_verificar_entorno.py` | the photographs in `originales/`, from the list `datos/imagenes.csv` |
| 2 · Curation | `01`, `02` (and `05` contact sheets, `08` per-condition lists) | `manifiesto.csv`, `splits.csv`, `resumen_*.csv`, `hojas/`, `listas/` |
| 3 · Training | `03`, `04` | `entrenamientos/`, `tabla_resultados.csv`; weights in `modelos/principal/` |
| 4 · What the model looks at | `06`, `13` | `explicabilidad/` |
| 5 · Cross-source test | `10`, `11`, `12` | `prueba_fuentes/`; weights in `modelos/fuentes/` |
| 6 · Statistics | `14`; analyses added in the review of the article: `21`–`28` | `revision/` (Tables S1–S19), `figuras*/curvas_aprendizaje.*` |
| 7 · Article figures and tables | `07`, `09`, `17`, `18`, `19` (and `05`, Figure 9) | `figuras/`, `figuras_en/`, `Eco-Curator_Supplementary_Tables_S1-S19.xlsx`, `Eco-Curator_Tablas_suplementarias_S1-S12.xlsx` |
| Tools | `replicar.py` (everything in order), `16` (compare a replication), `15` (package for reviewers), `verificar_datos.py` | — |

Each script's number is its place in the pipeline; `replicar.py` runs them in that order (section 6).

### Folders and files

```
eco-curator/
├── README.md, LEEME.md           this guide (English / Spanish)
├── CITATION.cff, LICENSE         how to cite; MIT licence of the code
│
├── 00a … 00d_*.py                stage 1: obtain and verify the photographs                  → section 4
├── 00_verificar_entorno.py       libraries, GPU, paths
├── 01 … 28_*.py                  stages 2 to 7: curation, training, analyses, figures and tables → section 4
├── replicar.py                   runs the whole study with one command                        → section 6
├── verificar_datos.py            which data each step needs is on disk; library versions
├── comun.py, comun_dataset.py    shared functions (paths, perceptual hash, conditions)
├── figuras_articulo/             code of the article's schematic figures (used by step 19)
│
├── config.json                   thresholds and hyper-parameters of the article; outputs to replica/   → section 8
├── config_articulo.json          same parameters, pointing at the published resultados/
├── requirements.txt              libraries (unpinned)
├── requirements-lock.txt         exact versions used for the article
│
├── datos/                        THE IMAGE LIST (no images)                                   → section 3
│   ├── imagenes.csv              the 13,353 photographs: source, ID, author, licence, hash
│   ├── especies.csv              the 19 species and their folders
│   └── macaulay/catalogo_ML.csv  the 8,702 Macaulay Library catalogue numbers to request
├── resultados/                   PUBLISHED RESULTS of the article (CSV, JSON, figures)        → section 5
├── modelos/                      WEIGHTS of the 113 trained models (Git LFS)                  → section 5.8
│
├── docs/                         detailed documentation (Spanish)
│   ├── DATOS.md                  what every script reads and writes, and how long it takes
│   ├── FLUJO_DE_IMAGENES.md      how each version of an image is produced and which condition uses it
│   └── APP.md                    guide to the graphical application (Spanish and English)
│
├── iniciar_app.bat / .sh         opens the graphical application (double-click on Windows)     → section 9
├── app/                          application code and its installation (PyTorch with or without GPU)
├── .streamlit/                   application settings
│
└── historial/                    how the experiments were originally run (now: replicar.py)
    ├── correr_experimentos.sh    training loop (conditions × models × seeds), Linux/WSL
    ├── correr_revision.sh        internal-review experiments (extra seeds, masking, area control)
    └── Fase1_resultados.ipynb    notebook that only reads resultados/ and shows tables and figures
```

Folders created when you run the code (not versioned): `originales/` (the photographs), `replica/` (your
replication: processed images, model weights, tables and figures).

---

## 3. The photographs (`datos/`)

The photographs belong to their authors and are **not redistributed**: all Macaulay Library photographs and 1,298
of the iNaturalist photographs are "all rights reserved". The repository holds the list and the scripts to obtain
them from the source platforms.

| Source | Photographs | How to obtain them |
|---|---:|---|
| iNaturalist | 4,651 | direct download: `python 00b_descargar_inaturalist.py` (~10 min) |
| Macaulay Library | 8,702 | free research request: `python 00c_macaulay.py --preparar-solicitud`, submitted at <https://support.ebird.org> → *Submit a ticket* → *The Macaulay Library (Media Requests)*; then `python 00c_macaulay.py --importar FOLDER` |

The Macaulay Library does not allow downloading other contributors' photographs from its website (Cornell Lab Terms
of Use, Sections II and III), so no script downloads them.

### `datos/imagenes.csv` — one row per photograph

| Column | Meaning |
|---|---|
| `especie`, `carpeta_raw` | species (class) and folder under `originales/` (`AMAZILIA CYANIFRONS` is a synonym folder merged into `SAUCEROTTIA CYANIFRONS`) |
| `archivo` | file name to save it as: `inat_<N>.jpg` or `ml_<N>.jpg` |
| `archivo_estudio` | name of the photograph in the study; join key with `archivo` in `resultados/splits.csv` and `manifiesto.csv` (used by steps 05, 09 and 18 to look up the license) |
| `fuente`, `tipo_id`, `id_origen` | platform; type of number (`observacion` or `foto` for iNaturalist, `ml_asset` for Macaulay) and the number |
| `url_referencia`, `observacion`, `foto_id` | public page of the photograph and its identifiers |
| `autor`, `atribucion`, `licencia` | author, attribution text to cite, licence |
| `fecha`, `pais`, `localidad`, `ancho`, `alto` | date, place and original size (from the platform) |
| `phash_global` | 64-bit perceptual hash (hex). A downloaded file is accepted as the same photograph if the Hamming distance is ≤ 6 |
| `como_obtener` | direct download or Macaulay Library request |

**Relation to the published results.** The results, weights and predictions currently in `resultados/` and `modelos/`
were obtained with a set that matches this list in 10,251 photographs; the other 3,102 are Macaulay Library
photographs of the same species.

---

## 4. The scripts, in the order they run

| Step | Script | What it does | Writes (in `resultados` of the config) |
|---|---|---|---|
| 0a | `00a_preparar_dataset.py` | creates `originales/<SPECIES>/`, summarises what to obtain | — |
| 0b | `00b_descargar_inaturalist.py` | downloads the iNaturalist photographs, 8 threads, resumable, hash-checked | `descarga_inaturalist.csv` |
| 0c | `00c_macaulay.py` | `--preparar-solicitud`: request file and text; `--importar`: files received | `solicitud_macaulay/`, `macaulay_importacion.csv` |
| 0d | `00d_verificar_dataset.py` | checks `originales/` holds exactly the 13,353 photographs | `verificacion_dataset.csv` |
| 0 | `00_verificar_entorno.py` | libraries, GPU, paths, photographs per species | — |
| 1 | `01_extraer.py` | YOLOv8m detection, full photo ≤ 512 px and bird crop; measurements | `manifiesto.csv`, `extraccion_info.json` |
| 2 | `02_filtrar_dividir.py` | filters, near-duplicates, split, conditions A–E | `splits.csv`, `resumen_*.csv`, `diagnostico.json`, `pares_duplicados.csv` |
| 3 | `03_entrenar.py` | trains one condition × model × seed (looped by `replicar.py` / `historial/correr_experimentos.sh`) | `entrenamientos/<run>/` |
| 4 | `04_resumir.py` | mean and SD across seeds; difference with A | `tabla_resultados.csv`, `tabla_por_corrida.csv` |
| 5 | `05_hojas_contacto.py` | contact sheets for visual inspection (third-party images, not versioned) | `hojas/` |
| 6 | `06_explicabilidad.py` | masking test and Grad-CAM in the bird box | `explicabilidad/` |
| 7 | `07_figuras.py` | figures of the article (`--idioma es` / `en`) | `figuras/`, `figuras_en/` |
| 8 | `08_exportar_datasets.py` | image lists or folders for each condition | `listas/` |
| 9 | `09_figuras_ejemplos.py` | example figures with openly licensed iNaturalist photographs and their credits | `figuras*/` |
| 10 | `10_prueba_fuentes.py` | cross-source test: train on Macaulay Library, test on Macaulay and on iNaturalist | `prueba_fuentes/` |
| 11 | `11_evaluar_con_recortes.py` | evaluates every cross-source model on bird crops | `prueba_fuentes/evaluacion_recortes_*` |
| 12 | `12_explicabilidad_fuentes.py` | masking and Grad-CAM in the cross-source test | `prueba_fuentes/explicabilidad_fuentes_*` |
| 13 | `13_control_area.py` | internal review: every model evaluated with both views, so the background available is the same | `explicabilidad/control_area_*` |
| 14 | `14_estadistica_revision.py` | bootstrap CIs, McNemar–Holm, luminance per species, cross-source by species, Welch t, area control, cut-bird scenarios | `revision/` (Tables S1–S12) |
| 15 | `15_empaquetar_revision.py` | restricted-access package for reviewers (images, lists, SHA-256); not published | outside the repository |
| 16 | `16_comparar_con_articulo.py` | compares a replication with the published figures | `comparacion_*.csv` |
| 17 | `17_tablas_suplementarias.py` | supplementary tables S1–S12 of the article (Spanish and English) from `revision/` | `Eco-Curator_*_S1-S12.xlsx` |
| 18 | `18_panel_gradcam.py` | Grad-CAM example panel of the article (photographs with CC0/CC BY license only) | `explicabilidad/fig14_panel_gradcam_*_es/en.png`, `creditos_panel_gradcam.csv` |
| 19 | `19_figuras_articulo.py` | schematic figures of the article (flowcharts, processing of one photograph, area control); code in `figuras_articulo/` | `figuras/fig01–fig06, fig12_*.png`, `figuras_en/` (same names) |
| 20 | `20_tablas_articulo.py` | main tables 10–12 of the article (cross-source test and crop scenarios), Spanish and English | `resultados/tablas_articulo/tabla10–12_es/en.csv` |
| 21 | `21_sensibilidad_umbrales.py` | sensitivity of the curation to the thresholds (Table S11): repeats filters and near-duplicates on `manifiesto.csv`, one threshold at a time, no retraining | `revision/sensibilidad_umbrales*.csv` |
| 22 | `22_analisis_por_especie.py` | per-species analysis (Table S12): per-species F1, correlation of the change in F1 with acceptance, dispersion among species | `revision/por_especie_*.csv` |
| 23 | `23_lineas_base_enmascarado.py` | chance baselines with unbalanced classes and sensitivity of the masking test to the detections | `revision/lineas_base_azar.csv`, `revision/enmascarado_sensibilidad*.csv` (Table S16) |
| 24 | `24_esfuerzo_entrenamiento.py` | training effort under early stopping (epochs, steps), its relation to macro-F1, and learning curves | `revision/esfuerzo_entrenamiento*.csv` (Table S14), `figuras*/curvas_aprendizaje.*` (Figure S1) |
| 25 | `25_composicion_por_especie.py` | detection and acceptance per species, class imbalance, composition of control D and of the cross-source test | `revision/composicion_*.csv`, `revision/desbalance_clases.csv` (Tables S17 and S18) |
| 26 | `26_por_especie_arquitectura.py` | accuracy, F1 and masking test by species, architecture and condition | `revision/por_especie_arquitectura*.csv` (Table S19) |
| 27 | `27_equivalencia.py` | equivalence tests (TOST) on the paired bootstrap of step 14 | `revision/equivalencia_macro_f1.csv` (Table S15) |
| 28 | `28_escalabilidad.py` | cost and scalability of the decision stage (time, memory, pairs compared, extrapolation) | `revision/escalabilidad_*` (Table S13) |

Times, inputs and outputs of each step: [docs/DATOS.md](docs/DATOS.md).

---

## 5. Published results (`resultados/`) and how to read them

Everything here was produced by the scripts above with `config_articulo.json`. Percentages are on a 0–100 scale
unless stated. Run folders are named `<condition>__<model>__s<seed>` (e.g. `C_curada__mobilenet_v3_large__s0`).
The `origen` column of several files keeps the absolute path the photograph had on the authors' machine
(`/home/aves/datasets_shared/aves_tolima/raw/<SPECIES>/<file>`); only the last two parts matter.

### 5.1 Curation (steps 1, 2 and 8)

| File | Content and how to read it |
|---|---|
| `manifiesto.csv` (`.jsonl` is the same, one JSON per line) | one row per photograph (13,353): size, YOLO confidence `conf`, number of birds `n_aves`, bird box `x1 y1 x2 y2`, box/photo area `area_ratio`, `nitidez` (variance of the Laplacian of the 256 px crop), brightness measures (`brillo_*`; `brillo_ave_p90` = 90th percentile inside the box), `phash_global` / `phash_recorte`, and the paths of the 512 px full photo and crop |
| `splits.csv` | the manifest plus the curation decision: `con_ave`, `area_pequena`, `borrosa`, `oscura`, `rescatada_melanica` (dark bird kept because YOLO confidence ≥ 0.70), `grupo_dup` (duplicate group), `curada` (accepted), `causa` (`aceptada`, `duplicado`, `sin_ave`, `area_pequena`, `borrosa`, `oscura`), `particion` (`train` 9,593 / `val` 1,886 / `test` 1,874) and `control_D` (in the random control) |
| `resumen_filtros.csv` | per species: photographs discarded by each cause and acceptance rate (total: 10,717 accepted, 80.3 %) |
| `resumen_condiciones.csv` | per species: images of each condition in train and val, and of each test set |
| `pares_duplicados.csv` | each discarded near-duplicate with the photograph kept (`ref_duplicado`) and the Hamming distances |
| `diagnostico.json` | thresholds used, counts per cause, quantiles of the measurements, group sizes and a check that no duplicate group crosses partitions (`fuga_entre_particiones`) |
| `extraccion_info.json` | date, time, images per second, GPU, versions and configuration of the extraction |
| `listas/<condition>_<partition>.csv` (step 8) | exact image list of each condition: `imagen` is the path relative to the processed-images folder (`recorte/…` or `completa/…`); `resumen_listas.csv` counts images and classes per list |

### 5.2 Main experiment (steps 3–4)

| File | Content and how to read it |
|---|---|
| `tabla_resultados.csv` | **the main result**: per `modelo`, `test` and `condicion`, mean and SD across seeds of `accuracy` and `macro_f1` (%), and `delta_f1_vs_A` = paired difference in macro-F1 with condition A (positive = better than A) |
| `tabla_por_corrida.csv` | the same per run (one row per model × condition × seed × test), also `balanced_accuracy` |
| `entrenamientos/<run>/metricas.json` | configuration, best epoch, validation macro-F1, parameters, training time, GPU, and for each test set: accuracy and macro-F1 (0–1 scale), recall and support per class, confusion matrix |
| `entrenamientos/<run>/historial.csv` | per epoch: training loss, validation accuracy and macro-F1, minutes |
| `entrenamientos/<run>/predicciones_test_*.csv` | per test photograph: true class, predicted class and confidence (0–1). Statistics of section 5.5 are computed from these files |

There are 80 runs: 5 conditions × 3 architectures × seeds 0–2, plus seeds 3–9 of MobileNetV3-Large added in the
authors' internal review. `tabla_resultados.csv` averages all seeds available (column `semillas`: 10 for MobileNetV3-Large, 3 for
the other two).

### 5.3 What the model looks at (step 6)

`explicabilidad/`, one file per architecture:

| File | Content |
|---|---|
| `enmascarado_resumen_<model>.csv` | accuracy and macro-F1 (%) per condition for `original`, `solo_ave` (everything outside the bird box erased) and `solo_fondo` (the bird box erased). High accuracy with `solo_fondo` means the model uses the background |
| `enmascarado_por_corrida_*`, `enmascarado_por_clase_*` | the same per seed and per species (recall) |
| `gradcam_resumen_<model>.csv`, `gradcam_por_corrida_*` | `energia_en_caja` (% of Grad-CAM activation inside the bird box), `area_caja` (% of the image the box covers) and `concentracion` = energy / area (> 1: the model looks at the bird more than chance) |
| `control_area_por_corrida.csv` (step 13) | every model evaluated with both views: `vista_entrenamiento` / `vista_evaluacion`, `variante` (original / bird only / background only), accuracy, macro-F1 and box area. Comparing models on the **same** `vista_evaluacion` removes the effect of how much background each view shows |
| `control_area_predicciones.csv.gz` | the prediction for every image behind the previous file (for paired tests) |

MobileNetV3-Large files cover seeds 0–9; the other architectures, seeds 0–2.

### 5.4 Cross-source test (steps 10–12)

`prueba_fuentes/`: 8 species with enough photographs in both sources (the platform of each photograph is taken from
`datos/imagenes.csv`); models trained only on Macaulay Library, tested
on Macaulay (`test_misma_fuente`) and on iNaturalist (`test_otra_fuente`, after removing photographs posted on both
platforms). Conditions: `completa`, `recorte`, `curada`.

| File | Content |
|---|---|
| `seleccion.csv` | the 7,704 photographs with a bird used, with `fuente` and `uso` (`train`, `val`, `test_misma_fuente`, `test_otra_fuente`) |
| `resumen_por_corrida.csv`, `resumen_completo.csv` | accuracy and macro-F1 per run on each test (all images / curated only) and `caida_f1` = same-source minus other-source macro-F1 (the generalisation loss) |
| `resumen.csv` | mean and SD across seeds (two header rows: metric, then `mean` / `std`) |
| `evaluacion_recortes_*` | the same models evaluated on bird crops (framed input, the intended use) |
| `explicabilidad_fuentes_*` | masking and Grad-CAM in this test |
| `<run>/metricas.json`, `<run>/historial.csv` | per run, as in 5.2 |
| `<run>/predicciones_test_{misma,otra}_fuente__{todas,curadas}.csv` | per test photograph: true and predicted class, for each test set |

### 5.5 Statistics of the internal review (step 14)

`revision/` (the supplementary tables S1–S12 of the article are compiled by step 17 in
`Eco-Curator_Supplementary_Tables_S1-S12.xlsx` and `Eco-Curator_Tablas_suplementarias_S1-S12.xlsx`):

| File | Content |
|---|---|
| `f1_ic_bootstrap.csv` | macro-F1 with 95 % CI (2,000 bootstrap resamples of the test images) per test, architecture and condition |
| `diferencias_ic_bootstrap.csv` | paired differences between conditions (`par`, e.g. `C-A`) with CI, bootstrap p and Holm-corrected p |
| `mcnemar_holm.csv` | exact McNemar per architecture, pair and seed: images only the first / only the second model got right; p and Holm p |
| `luminancia_por_especie.csv` | effect of the darkness criterion per species (35th percentile of the whole crop vs 90th percentile in the box) |
| `aceptacion_fuente_por_especie.csv`, `aceptacion_fuente_resumen.json` | acceptance rate by source within each species |
| `fuentes_f1_ic.csv`, `fuentes_diferencias_ic.csv`, `fuentes_por_especie.csv` | cross-source test with CIs, paired differences and accuracy per species |
| `solo_fondo_pruebas.csv` | background-only accuracy: Welch t test between conditions across seeds, Holm-corrected |
| `control_area_pruebas.csv` | area control: background-only accuracy with the same evaluation view (full photo or crop) for every model, Welch t test across seeds, Holm-corrected (Table S9) |
| `escenarios_ave_cortada.csv`, `escenarios_distribucion.csv` | accuracy (original, bird only, background only) split by how much of the bird box falls inside the 224 × 224 centre crop used to evaluate full photographs (Table S10) |
| `tiempos.csv` | training minutes, best epoch, images and steps per run |
| `cifras_texto.json`, `reflejo_borde_exactitud.csv` | figures quoted in the text that come straight from the data: crops completed by mirroring the border and their accuracy, curated images with several detections, images without detection, range of acceptance per species |
| `verificacion_referencias.md` | check of every reference of the manuscript against its source |

All statistics use every seed available for the five conditions of each architecture (10 for MobileNetV3-Large, 3
for EfficientNet-B0 and ConvNeXt-Tiny; column `semillas`). McNemar is run per seed and Holm-corrected over all tests of
each test set.

### 5.6 Figures and other files

| Path | Content |
|---|---|
| `figuras/` (Spanish), `figuras_en/` (English) | Only the figures of the article, PNG at 300 dpi and named as in the article: `fig01_flujo` to `fig08_ejemplos_causas`, `fig10_macro_f1_mobilenet_v3_large`, `fig11_enmascarado_mobilenet_v3_large`, `fig12_control_area` and `fig13_gradcam_en_caja_mobilenet_v3_large` (Figures 10, 11 and 13 show MobileNetV3-Large; the other two architectures are in Tables 7 and 8). Figure 9 (`hojas/`) and Figure 14 (`explicabilidad/`) are not versioned because they contain third-party photographs. `07_figuras.py --modelo <architecture>` draws Figures 10, 11 and 13 for another architecture, and `--extra` adds support plots not used in the article (`extra_*`: validation curves, recall per species, confusion matrices) |
| `figuras*/creditos_figuras_ejemplos.csv`, `licencias_inat.json` | author, licence and attribution of the openly licensed iNaturalist photographs shown in `fig8` and `fig9` (step 9) |
| `verificacion_datos.json` | data present for each step and library versions when the results were produced |

### 5.7 Audit trail: how the published results were run

| File | What it records |
|---|---|
| `registros/corrida.log` | console output of the first training batch (2 October 2026): MobileNetV3-Large, seeds 0–2, every epoch |
| `registros/corrida2.log` | EfficientNet-B0 and ConvNeXt-Tiny, seeds 0–2 (2–3 October 2026) |
| `registros/corrida_revision.log` | internal-review batch (9 October 2026, `historial/correr_revision.sh`): MobileNetV3-Large seeds 3–9, masking with 10 seeds, area control, data check |
| `prueba_fuentes/*.log` | console output of steps 10, 11 and 12 |
| `verificacion_datos.log`, `verificacion_datos.json` | environment (Python 3.10.21, torch 2.14.0, ultralytics 8.4.164, RTX 4070 Laptop, WSL2) and data present at each check |
| `extraccion_info.json` | extraction of the 13,353 photographs on 2 October 2026: 285 s, 47 images/s |
| `entrenamientos/<run>/metricas.json` | the full configuration used by each run, its GPU and its training time |

### 5.8 Model weights (`modelos/`)

The weights of every published model, stored with Git LFS (install it with `git lfs install` before cloning, or the
files arrive as small text pointers): 4.0 GB in total.

| Path | Content |
|---|---|
| `modelos/principal/<condition>__<model>__s<seed>.pt` | the 80 models of the main experiment (results in `resultados/entrenamientos/<same name>/`) |
| `modelos/fuentes/<condition>__<model>__s<seed>.pt` | the 33 models of the cross-source test (results in `resultados/prueba_fuentes/<same name>/`) |
| `modelos/catalogo_modelos.csv` | one row per model: condition, architecture, seed, size, SHA-256, best epoch and the macro-F1 it obtained |
| `modelos/SHA256SUMS.txt` | checksums (`cd modelos && sha256sum -c SHA256SUMS.txt`) |

Each file is a PyTorch `state_dict` of the torchvision architecture with a 19-class head, 6 classes for the cross-source models (`crear_modelo` in `03_entrenar.py`;
the same function loads them). With `config_articulo.json` (keys `pesos_principal` and `pesos_fuentes`) steps 06, 11,
12 and 13 use these weights directly, so an auditor can recompute the masking test, Grad-CAM, area control and
cross-source evaluation without retraining (the processed images are still needed: run steps 00a–01 first).

Not included, on purpose: contact sheets and Grad-CAM panels (`hojas/`, `explicabilidad/fig14_panel_gradcam_*`), because they
show third-party photographs; and the files of an earlier attempt to rebuild the dataset (`inventario_raw.csv`,
`macaulay_para_descargar.csv`, `reconstruccion_inat.csv`), superseded by steps 00a–00d.

---

## 6. Replicate the training

**You need:** Python 3.10+, an NVIDIA GPU (tested on an RTX 4070 Laptop, 8 GB) and about 15 GB of free disk space.
About 15 h of training on that GPU; it can be interrupted and resumed.

```bash
# 1) PyTorch for your CUDA version, from https://pytorch.org/get-started/locally/
#    (the article used torch 2.14.0 and torchvision 0.29.0)
# 2) the rest, with the exact versions used for the article:
pip install -r requirements-lock.txt

# 3) the photographs (section 3)
python 00a_preparar_dataset.py
python 00b_descargar_inaturalist.py
python 00c_macaulay.py --preparar-solicitud      # send the request; when the files arrive:
python 00c_macaulay.py --importar RECEIVED_FOLDER
python 00d_verificar_dataset.py                  # must report 13,353 of 13,353 verified

# 4) everything else, with one command (Windows, Linux, macOS or WSL)
python replicar.py --prueba                      # ~15-minute check: dataset, GPU, detection, split, one short run
python replicar.py                               # the whole study; if it stops: python replicar.py --desde STAGE
```

`replicar.py` runs: dataset check (00d) → environment (00) → detection and crops (01) → filters, split and image lists (02, 08) →
5 conditions × 3 architectures × 3 seeds plus 7 more MobileNetV3 seeds (03) → result table (04) → masking and
Grad-CAM of the three architectures (06) → area control (13) → cross-source test (10, 11, 12) → statistics (14) →
supplementary tables (17) → figures (07, 09) and contact sheets (05) → comparison with the article (16). Finished training runs are skipped when it is relaunched.

Everything goes to `replica/` (`replica/resultados/` and `replica/datos_procesados/`); `resultados/` is never
overwritten. At the end, `replica/resultados/comparacion_con_articulo.csv` puts the published and the replicated
macro-F1 side by side.

**What a run looks like.** On the authors' machine (RTX 4070 Laptop, WSL2) the extraction took 5 min (47 images/s)
and one training run took on average 6.7 min with MobileNetV3-Large, 10.4 min with EfficientNet-B0 and 17.1 min with
ConvNeXt-Tiny: 12.4 h for the 80 runs, plus about 2 h for the cross-source test. For each run the console prints the
loss, validation accuracy and macro-F1 of every epoch, exactly as in `resultados/registros/corrida.log`; training
stops after 8 epochs without improvement.

**What to expect.** Because the list differs from the published set in 3,102 photographs and GPU training is not
bit-for-bit deterministic, expect differences of a few tenths of a point in macro-F1. What should hold is the order of the
conditions and the sign of the differences with condition A.

Each step can also be run by hand (`python 01_extraer.py`, `bash historial/correr_experimentos.sh`, …).

---

## 7. Regenerate tables, figures and statistics without images

Steps 02, 04, 07, 08 and 14 only need the CSV files of `resultados/`. Point them at the published results with
`ECO_CONFIG`:

```bash
ECO_CONFIG=config_articulo.json python 04_resumir.py
ECO_CONFIG=config_articulo.json python 07_figuras.py --modelo mobilenet_v3_large --idioma en
ECO_CONFIG=config_articulo.json python 14_estadistica_revision.py
```

(On Windows PowerShell: `$env:ECO_CONFIG="config_articulo.json"` before the command.) This rewrites the files in
`resultados/` with the same values; `git diff` shows any change. `historial/Fase1_resultados.ipynb` displays the tables and
figures without recomputing anything.

---

## 8. Configuration (`config.json`)

| Key | Meaning (value used in the article) |
|---|---|
| `raw_root` | folder of the original photographs (`originales`) |
| `manifiesto`, `seleccion_csv` | image list and species list (`datos/imagenes.csv`, `datos/especies.csv`) |
| `data_out` | processed images and model weights (`replica/datos_procesados`) |
| `resultados` | tables and figures (`replica/resultados`; `resultados` in `config_articulo.json`) |
| `yolo` | YOLOv8m, COCO class 14 (bird), 640 px, detection confidence 0.10 |
| `recorte`, `completa` | crop margin 10 %, images saved at ≤ 512 px, measurements on a 256 px crop |
| `filtros` | bird confidence ≥ 0.25, box area ≥ 1.5 %, sharpness ≥ 60, brightness p90 ≥ 70 (≥ 45 if confidence ≥ 0.70), duplicates: Hamming ≤ 10 (photo) / ≤ 6 (crop), partition groups ≤ 12 |
| `split` | 70 / 15 / 15, seed 42 |
| `entrenamiento` | 224 px, batch 64, 30 epochs, patience 8, AdamW lr 3e-4, weight decay 0.05, label smoothing 0.1, 2 warm-up epochs, steps of condition A for all |

Relative paths are relative to the repository folder; absolute paths also work (e.g. a WSL disk). Every run saves a
copy of the configuration it used. Changing a filter threshold only requires repeating step 02 onwards.

---

## 9. Graphical application

`app/app.py` offers the curation steps (measure, filter, review, export) in a browser interface, in Spanish and English,
on your own computer (your images are not uploaded anywhere). It uses the same functions as `01_extraer.py` and
`02_filtrar_dividir.py`. It does not train models.

- **Windows:** double-click `iniciar_app.bat`. **Linux / macOS / WSL:** `bash iniciar_app.sh`.
- The first run creates a private environment and installs the dependencies (several minutes, 3–6 GB, internet);
  then it opens at <http://localhost:8501>.
- **GPU (optional):** only an up-to-date NVIDIA driver is needed. If the sidebar says "No GPU" on a machine that has
  one, close the application and double-click `app\activar_gpu.bat` once.

Details: [docs/APP.md](docs/APP.md).

---

## 10. What is not in the repository

| Not included | Why / where it comes from |
|---|---|
| Original photographs (`originales/`) | third-party rights; obtained with steps 00a–00d |
| Processed images (512 px full photos and crops) and contact sheets | derived from third-party photographs; regenerated by step 01 |
| Weights of *your* models | written to `replica/datos_procesados/` by training (`replicar.py`); the published weights are in `modelos/` |
| Your replication (`replica/`) | produced locally |

---

## 11. Authors, article, funding, licence and citation

**Authors**
- Oscar Augusto Diaz Triana — Universidad Cooperativa de Colombia, Ibagué, Colombia (oscar.diaz@campusucc.edu.co)
- Fernando Gutierrez Portela — Universidad Cooperativa de Colombia, Ibagué, Colombia
- Nelly Clavijo Bustos — Universidad Cooperativa de Colombia, Ibagué, Colombia
- Carlos Andres Diaz Santacruz — Universidad de Ibagué, Ibagué, Colombia
- Carlos Giovanny Hidalgo Suarez — Universidad de San Buenaventura, Cali, Colombia
- Carlos M. Paredes — Universidad de San Buenaventura, Cali, Colombia

**Article.** *Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a
Fine-Grained Classifier Learns.* Animals 2027, 17(1), 45. https://doi.org/10.3390/ani0004745623

**Funding.** Research Committee (CONADI) of the Universidad Cooperativa de Colombia, project ID3636, "Development of a
multiclass classification system with convolutional neural networks for the identification of birds in Ibagué:
fostering environmental awareness in municipal schools".

**Licence.** Code: MIT (`LICENSE`). The image list and the results are metadata; the photographs keep their authors'
licences (column `licencia` of `datos/imagenes.csv`). The detector is used through the `ultralytics` package
(AGPL-3.0), which is not included.

**How to cite.** If Eco-Curator helps your work, please cite the article:

> Diaz Triana, O.A.; Gutierrez Portela, F.; Clavijo Bustos, N.; Diaz Santacruz, C.A.; Hidalgo Suarez, C.G.; Paredes, C.M. Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a Fine-Grained Classifier Learns. *Animals* **2027**, *17*(1), 45. https://doi.org/10.3390/ani0004745623

```bibtex
@article{diaztriana2027ecocurator,
  author  = {Diaz Triana, Oscar Augusto and Gutierrez Portela, Fernando and Clavijo Bustos, Nelly and Diaz Santacruz, Carlos Andres and Hidalgo Suarez, Carlos Giovanny and Paredes, Carlos M.},
  title   = {Eco-Curator: Reproducible Curation of Citizen-Science Bird Images and Its Effect on What a Fine-Grained Classifier Learns},
  journal = {Animals},
  year    = {2027},
  volume  = {17},
  number  = {1},
  pages   = {45},
  doi     = {10.3390/ani0004745623}
}
```

To cite the software itself, use the Zenodo DOI https://doi.org/10.5281/zenodo.23165920 (all versions) or
[CITATION.cff](CITATION.cff).

**Help and collaboration.** Questions and problems: open an [issue](https://github.com/oscar1485/eco-curator_t/issues).
We are looking for photographs from fixed cameras to test the method in the field. If you have some, write to
oscar.diaz@campusucc.edu.co.
