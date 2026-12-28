"""Checks for the data split and the SVM features. Run: python -m pytest"""
import numpy as np
import pandas as pd
from PIL import Image

from src import data
from src.config import CLASSES
from src.train_svm import photo_features


def make_table(per_class=100):
    return pd.DataFrame([{"path": f"{label}/{i}.jpg", "label": label}
                         for label in CLASSES for i in range(per_class)])


def test_split_sizes_and_no_photo_in_two_parts():
    table = data.split_photos(make_table())
    assert table["path"].is_unique
    counts = pd.crosstab(table["label"], table["split"])
    assert (counts["train"] == 70).all()
    assert (counts["val"] == 15).all() and (counts["test"] == 15).all()


def test_split_is_the_same_every_time():
    assert data.split_photos(make_table()).equals(data.split_photos(make_table()))


def test_listing_skips_junk_and_unwanted_classes(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    for name in ("Glass/a.jpg", "Glass/._a.jpg", "Vegetation/b.jpg", "Glass/notes.txt",
                 "Miscellaneous Trash/c.jpg", "Miscellaneous Trash/copy.jpg"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(name.replace("copy", "c"))
    photos = data.list_photos(tmp_path, data.REALWASTE_MAP)
    assert photos["label"].tolist() == ["glass", "trash", "trash"]
    assert len(data.remove_exact_copies(photos)) == 2


def test_photo_features_are_102_numbers(tmp_path):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (300, 200), "red").save(photo)
    features = photo_features(photo)
    assert features.shape == (48 + 10 + 18 + 26,) and np.isfinite(features).all()
