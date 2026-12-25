# eco-curator

Prepare wildlife photographs for training image classifiers, and test whether a classifier sees the animal or the background.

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

## More

[Article](https://doi.org/10.3390/ani0004745623) · [Code and data of the study](https://github.com/oscar1485/eco-curator_t) · [Archive](https://doi.org/10.5281/zenodo.23165920)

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
