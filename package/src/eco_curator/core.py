"""Public functions. The curation itself is the code used in the article (_extraer.py, _filtrar.py), unchanged."""
import contextlib
import io
import json
import shutil
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from . import _extraer as ext
from . import _filtrar as fil
from ._comun import IMG_EXTS

SUBJECTS = {"bird": 14, "cat": 15, "dog": 16, "horse": 17, "sheep": 18, "cow": 19,
            "elephant": 20, "bear": 21, "zebra": 22, "giraffe": 23}        # COCO classes; validated on birds only
REASONS = {"aceptada": "accepted", "duplicado": "near_duplicate", "sin_ave": "no_animal_found",
           "area_pequena": "too_small", "borrosa": "blurry", "oscura": "too_dark"}
COLUMNS = {"origen": "photo", "clase": "class", "decision": "decision", "particion": "split", "conf": "confidence",
           "n_aves": "animals_found", "area_ratio": "box_area_ratio", "nitidez": "sharpness",
           "brillo_ave_p90": "brightness_on_animal", "ref_duplicado": "duplicate_of", "grupo_dup": "duplicate_group",
           "x1": "x1", "y1": "y1", "x2": "x2", "y2": "y2", "ancho": "width", "alto": "height",
           "ruta_completa": "full_image", "ruta_recorte": "crop_image"}
THRESHOLDS = {"min_confidence": "conf_min", "min_area": "area_min", "min_sharpness": "nitidez_min",
              "min_brightness": "brillo_min"}
MEAN_BGR = (104, 116, 124)      # ImageNet mean colour, as in the masking test of the article


def _has_images(folder):
    return any(f.is_file() and f.suffix.lower() in IMG_EXTS for f in folder.iterdir())


def _config(photos, work, subject, detector, thresholds):
    cfg = json.loads(resources.files("eco_curator").joinpath("defaults.json").read_text(encoding="utf-8"))
    try:
        import torch
        gpu = torch.cuda.is_available()
    except ImportError as e:
        raise RuntimeError("PyTorch is required: see https://pytorch.org") from e
    cfg.update(raw_root=str(photos), data_out=str(work / "images"), resultados=str(work / "details"))
    cfg["yolo"].update(pesos=detector, clase_ave=SUBJECTS[subject], workers=0, batch=16 if gpu else 4)
    for k, v in (thresholds or {}).items():
        if k not in THRESHOLDS:
            raise ValueError(f"Unknown threshold {k!r}. Options: {', '.join(THRESHOLDS)}")
        cfg["filtros"][THRESHOLDS[k]] = v
    return cfg


def curate(photos, out, subject="bird", detector="yolov8m.pt", view="crop", thresholds=None, progress=None):
    """Curate a folder of photographs with one subfolder per class (or a single folder of images).

    Writes to `out`: dataset/<train|val|test>/<class>/ (accepted photographs), decisions.csv (one row per photograph,
    with the reason and the measurements) and summary.csv. Returns the decisions as a DataFrame.
    progress(done, total, images_per_second), if given, is called after each batch.
    """
    photos, out = Path(photos).expanduser().resolve(), Path(out).expanduser().resolve()
    if subject not in SUBJECTS:
        raise ValueError(f"Unknown subject {subject!r}. Options: {', '.join(SUBJECTS)}")
    if view not in ("crop", "full"):
        raise ValueError("view must be 'crop' or 'full'")
    if not photos.is_dir():
        raise FileNotFoundError(f"Folder not found: {photos}")
    if out == photos or photos in out.parents:
        raise ValueError("The output folder must be outside the photo folder")
    classes = sorted(d.name for d in photos.iterdir() if d.is_dir() and not d.name.startswith(".") and _has_images(d))
    root = photos
    if not classes:
        if not _has_images(photos):
            raise ValueError(f"No images found in {photos} or its subfolders")
        root, classes = photos.parent, [photos.name]
    if (out / "decisions.csv").exists():
        shutil.rmtree(out / "dataset", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    cfg = _config(root, work, subject, detector, thresholds)
    settings = json.dumps([str(root), classes, subject, detector])
    mark = work / "run.json"                       # measurements are reused only for the same photos and detector
    if work.exists() and (not mark.exists() or mark.read_text(encoding="utf-8") != settings):
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    mark.write_text(settings, encoding="utf-8")

    with contextlib.redirect_stdout(io.StringIO()):          # the original messages are in Spanish
        ext.extraer(cfg, [(c, c) for c in classes], progreso=progress)
    df, _, unreadable = fil.cargar_manifiesto(cfg["resultados"])
    if df.empty:
        raise ValueError("None of the images could be read")
    df = fil.curar(df, cfg)
    df["decision"] = df["causa"].map(REASONS)
    table = df[list(COLUMNS)].rename(columns=COLUMNS)

    column = "ruta_recorte" if view == "crop" else "ruta_completa"
    for _, r in df[df["curada"]].iterrows():
        src = work / "images" / r[column]
        dst = out / "dataset" / r["particion"] / r["clase"] / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    table.to_csv(out / "decisions.csv", index=False)
    s = pd.crosstab(table["class"], table["decision"]).reindex(columns=list(REASONS.values()), fill_value=0)
    s.insert(0, "photos", s.sum(axis=1))
    s.loc["TOTAL"] = s.sum()
    s["accepted_%"] = (100 * s["accepted"] / s["photos"]).round(1)
    s.to_csv(out / "summary.csv")
    (out / "settings.json").write_text(json.dumps(
        {"subject": subject, "detector": detector, "view": view, "filters": cfg["filtros"], "split": cfg["split"],
         "unreadable_files": sorted(unreadable["origen"])}, indent=2), encoding="utf-8")
    table.attrs["summary"] = s
    return table


def make_masks(project, split="test"):
    """From a curated project, write three versions of each photograph: original, animal_only and background_only.

    Returns a DataFrame with the columns variant, class, path and box_area. split: train, val, test or all.
    """
    import cv2
    project = Path(project).expanduser().resolve()
    if not (project / "decisions.csv").exists():
        raise FileNotFoundError(f"{project} has no decisions.csv: run curate first")
    t = pd.read_csv(project / "decisions.csv", dtype={"class": str})
    t = t[t["decision"] == "accepted"]
    if split != "all":
        t = t[t["split"] == split]
    if t.empty:
        raise ValueError(f"No accepted photographs in split {split!r}; try split='all'")
    out = project / "masks" / split
    shutil.rmtree(out, ignore_errors=True)
    rows = []
    for _, r in t.iterrows():
        img = ext.leer_imagen(str(project / "work" / "images" / r["full_image"]))
        h, w = img.shape[:2]
        fx, fy = w / r["width"], h / r["height"]
        x1, x2 = int(np.floor(r["x1"] * fx)), int(np.ceil(r["x2"] * fx))
        y1, y2 = int(np.floor(r["y1"] * fy)), int(np.ceil(r["y2"] * fy))
        background = img.copy()
        cv2.rectangle(background, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), MEAN_BGR, -1)
        animal = np.empty_like(img)
        animal[:] = MEAN_BGR
        animal[y1:y2, x1:x2] = img[y1:y2, x1:x2]
        for variant, image in (("original", img), ("animal_only", animal), ("background_only", background)):
            p = out / variant / r["class"] / Path(r["full_image"]).name
            ext.guardar_jpg(p, image)
            rows.append({"variant": variant, "class": r["class"], "path": str(p), "box_area": r["box_area_ratio"]})
    table = pd.DataFrame(rows)
    table.to_csv(out / "masks.csv", index=False)
    return table


def background_reliance(predict, project, split="test"):
    """Does your classifier recognise the animal or its surroundings?

    predict: function that receives a list of image paths and returns a list of class names (any framework).
    Returns accuracy (%) on the original, animal-only and background-only photographs, and the accuracy of always
    answering the most common class. Background-only accuracy well above that baseline means reliance on the background.
    """
    m = make_masks(project, split)
    pred = [str(p) for p in predict(m["path"].tolist())]
    if len(pred) != len(m):
        raise ValueError(f"predict returned {len(pred)} labels for {len(m)} images")
    m["hit"] = np.array(pred) == m["class"].to_numpy()
    acc = m.groupby("variant")["hit"].mean()
    res = {v: round(100 * float(acc[v]), 1) for v in ("original", "animal_only", "background_only")}
    res["most_common_class"] = round(100 * float(m[m.variant == "original"]["class"].value_counts(normalize=True).iloc[0]), 1)
    res["photographs"] = int((m["variant"] == "original").sum())
    return res
