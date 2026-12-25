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

## Curate your photographs

Put your photographs in one folder per species and run:

```bash
pip install eco-curator
eco-curator curate my_photos --out curated
```

Eco-Curator finds the bird in each photograph, crops it, discards blurry or dark photographs and near-duplicates, and
splits the rest into training, validation and test. Near-duplicates never end up in different splits.

You get:

| File | Content |
|---|---|
| `curated/dataset/` | accepted photographs, as `train/species/`, `val/species/`, `test/species/` |
| `curated/decisions.csv` | every photograph, with its decision, the reason and the measurements |
| `curated/summary.csv` | accepted and discarded photographs per species |

The first run downloads the detector (about 50 MB). It works without a GPU, only more slowly. Your photographs stay on
your computer.

## Test what your classifier looks at

This works with any framework. You provide a function that receives image paths and returns class names:

```python
from eco_curator import background_reliance

print(background_reliance(my_model_predict, "curated"))
```

It returns the accuracy on the original photographs, with only the animal visible and with only the background visible.
If the last one is well above `most_common_class`, your model relies on the background.

To get only the masked images: `eco-curator masks curated`.

## Other animals

The method was evaluated on birds. `--subject` also accepts cat, dog, horse, sheep, cow, elephant, bear, zebra and
giraffe, which the detector knows but we have not validated. Check `decisions.csv` before using those results.

## Prefer a window to a command line?

The same curation is available as an application in English and Spanish. Download this repository and open
`iniciar_app.bat` (Windows) or run `bash iniciar_app.sh` (Linux, macOS). See the [application guide](docs/APP.md).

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
