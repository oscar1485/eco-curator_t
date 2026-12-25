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

It opens in the browser at `http://localhost:8501`. It does not run the masking test. Details in the
[application guide](docs/APP.md).

## Other animals

The method was evaluated on birds. `--subject` (or `subject=` in Python) also accepts cat, dog, horse, sheep, cow,
elephant, bear, zebra and giraffe, which the detector knows but we have not validated. Check `decisions.csv` before
using those results. It does not work for insects or plants.

## Replicate the study

The image list, scripts, results and weights of the 113 trained models are here. Start with the
[replication guide](docs/REPLICATION.md).

## Help and collaboration

Questions and problems: open an [issue](https://github.com/oscar1485/eco-curator_t/issues). We are looking for
photographs from fixed cameras to test the method in the field. If you have some, write to oscar.diaz@campusucc.edu.co.

## Cite

If Eco-Curator helps your work, please cite the article:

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

## Licence

MIT. The detector comes from the `ultralytics` package, which has its own licence (AGPL-3.0).
