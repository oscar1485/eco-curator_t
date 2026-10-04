# Eco-Curator

Reproducible curation of citizen-science bird images and its effect on what a
fine-grained classifier learns. Code, configuration and per-image manifests for
the study on 19 bird species endemic to Colombia that occur in Tolima.

*Código, configuración y manifiestos del estudio. Instrucciones en español en [LEEME.md](LEEME.md).*

## What is here

| Path | Content |
|---|---|
| `01_extraer.py` | Bird detection (YOLOv8m), crop and per-image measurements |
| `02_filtrar_dividir.py` | Filters, near-duplicate removal and leakage-free 70/15/15 split |
| `03_entrenar.py`, `correr_experimentos.sh` | Training of the five conditions (3 architectures × 3 seeds) |
| `04_resumir.py` | Result tables |
| `06_explicabilidad.py` | Masking test and Grad-CAM |
| `07_figuras.py` | Figures of the article |
| `08_exportar_datasets.py` | Image lists / folders for each condition |
| `config.json` | All thresholds and paths |
| `resultados/` | Manifests (`manifiesto.csv`, `splits.csv`), image lists per condition, metrics of the 45 runs and explainability tables |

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
```

Steps 02, 04, 07 and 08 run from the published manifests without the images.

## Funding

Universidad Cooperativa de Colombia, project INV3636.

## License

Code: MIT (see `LICENSE`). The detector is used through the `ultralytics`
package (AGPL-3.0), which is not included in this repository.

## How to cite

See `CITATION.cff`. DOI: *to be added after the first release*.
