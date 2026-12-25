"""Run with: pytest. The detector is replaced, so no weights are downloaded."""
import sys
import types

import cv2
import numpy as np
import pandas as pd
import pytest

import eco_curator as ec
from eco_curator.cli import main

BOX = (60, 50, 200, 190)


class FakeYOLO:
    def __init__(self, weights): pass

    def predict(self, images, **kw):
        def arr(a): return types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array(a, float)))
        return [types.SimpleNamespace(boxes=types.SimpleNamespace(
            xyxy=arr([BOX] if im.std() > 1 else np.zeros((0, 4))), conf=arr([.9] if im.std() > 1 else []))) for im in images]


@pytest.fixture
def photos(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    rng = np.random.default_rng(0)
    for c in ("species one", "species_two"):
        d = tmp_path / "photos" / c
        d.mkdir(parents=True)
        for i in range(8):
            im = cv2.resize(rng.integers(0, 255, (12, 15, 3), np.uint8), (300, 240), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(d / f"{i}.png"), im)
            if i == 0:
                cv2.imwrite(str(d / "copy.jpg"), im)
        cv2.imwrite(str(d / "empty.png"), np.full((240, 300, 3), 128, np.uint8))
        (d / "broken.jpg").write_bytes(b"x")
    return tmp_path / "photos"


def test_curate(photos, tmp_path):
    t = ec.curate(photos, tmp_path / "out")
    n = t["decision"].value_counts()
    assert n["accepted"] == 16 and n["near_duplicate"] == 2 and n["no_animal_found"] == 2
    assert len(list((tmp_path / "out/dataset").rglob("*.jpg"))) == 16
    assert (t.groupby("duplicate_group")["split"].nunique() == 1).all()
    t2 = ec.curate(photos, tmp_path / "out", thresholds={"min_sharpness": 1e9})      # reuses the measurements
    assert (t2["decision"] == "accepted").sum() == 0 and not (tmp_path / "out/dataset").exists()


def test_masks_and_background_reliance(photos, tmp_path):
    ec.curate(photos, tmp_path / "out")
    m = ec.make_masks(tmp_path / "out", "all")
    one = m.groupby("variant").first()["path"]
    o, a, b = (cv2.imread(one[v]).astype(int) for v in ("original", "animal_only", "background_only"))
    x1, y1, x2, y2 = BOX
    assert np.abs(b[y1 + 9:y2 - 9, x1 + 9:x2 - 9] - (104, 116, 124)).max() < 12
    assert np.abs(a[y1 + 9:y2 - 9, x1 + 9:x2 - 9] - o[y1 + 9:y2 - 9, x1 + 9:x2 - 9]).mean() < 5
    assert np.abs(a[:30] - (104, 116, 124)).max() < 12
    truth = dict(zip(m["path"], m["class"]))
    r = ec.background_reliance(lambda ps: [truth[p] if "animal_only" not in p else "?" for p in ps], tmp_path / "out", "all")
    assert r == {"original": 100.0, "animal_only": 0.0, "background_only": 100.0, "most_common_class": 50.0, "photographs": 16}


def test_errors(photos, tmp_path):
    for call in (lambda: ec.curate(photos, photos / "out"), lambda: ec.curate(photos, tmp_path / "o", subject="unicorn"),
                 lambda: ec.curate(photos, tmp_path / "o", thresholds={"x": 1})):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(SystemExit):
        main(["curate", str(tmp_path / "missing"), "--out", str(tmp_path / "o")])


def test_single_folder(photos, tmp_path):
    t = ec.curate(photos / "species_two", tmp_path / "out")
    assert set(t["class"]) == {"species_two"} and len(t) == 10
