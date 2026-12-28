"""Download the photos and split them.

    python -m src.data             download TrashNet and create splits.csv
    python -m src.data realwaste   download RealWaste (extra test photos only)
"""
import hashlib
import shutil
import sys
import urllib.request
import zipfile

import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from src.config import (CLASSES, DATA_DIR, REALWASTE_DIR, ROOT, SEED,
                        SPLITS_CSV, TRASHNET_DIR)

TRASHNET_URL = ("https://huggingface.co/datasets/garythung/trashnet/"
                "resolve/main/dataset-resized.zip")
REALWASTE_URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"

# RealWaste folder name -> our class name. Food Organics, Textile Trash and
# Vegetation are left out because our model has no class for them.
REALWASTE_MAP = {
    "Cardboard": "cardboard",
    "Glass": "glass",
    "Metal": "metal",
    "Paper": "paper",
    "Plastic": "plastic",
    "Miscellaneous Trash": "trash",
}
PHOTO_TYPES = {".jpg", ".jpeg", ".png"}


def load_photo(path):
    """Open a photo the right way up, as a normal red-green-blue image."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def download_and_unzip(url, folder):
    """Download a zip file and unpack it into `folder`, unless already done."""
    if folder.exists():
        print(f"Already downloaded: {folder}")
        return
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / f"{folder.name}.zip"
    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as reply, open(zip_path, "wb") as out:
        shutil.copyfileobj(reply, out)

    # Unpack under a temporary name, so a crash never leaves a half-full folder.
    temporary = folder.with_name(folder.name + "_unpacking")
    shutil.rmtree(temporary, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(temporary)
    temporary.rename(folder)
    zip_path.unlink()


def list_photos(folder, folder_to_class):
    """Return a table with one row (path, label) per photo."""
    rows = []
    for path in sorted(folder.rglob("*")):
        is_mac_junk = "__MACOSX" in path.parts or path.name.startswith("._")
        if path.suffix.lower() not in PHOTO_TYPES or is_mac_junk:
            continue
        label = folder_to_class.get(path.parent.name)
        if label:
            rows.append({"path": path.relative_to(ROOT).as_posix(), "label": label})
    if not rows:
        raise SystemExit(f"No photos found in {folder}. Run the download first.")
    return pd.DataFrame(rows)


def remove_exact_copies(photos):
    """Keep one of each identical file, so a test photo is never a training photo."""
    fingerprints = photos["path"].map(
        lambda path: hashlib.md5((ROOT / path).read_bytes()).hexdigest())
    return photos[~fingerprints.duplicated()].reset_index(drop=True)


def split_photos(photos):
    """Split 70% train, 15% val, 15% test, with the same class mix in each part."""
    train, rest = train_test_split(
        photos, test_size=0.30, stratify=photos["label"], random_state=SEED)
    val, test = train_test_split(
        rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
    parts = [train.assign(split="train"), val.assign(split="val"),
             test.assign(split="test")]
    return pd.concat(parts).sort_values("path").reset_index(drop=True)


def load_split(name):
    """Return the rows of splits.csv for "train", "val" or "test"."""
    table = pd.read_csv(SPLITS_CSV)
    return table[table["split"] == name].reset_index(drop=True)


def load_realwaste():
    return list_photos(REALWASTE_DIR, REALWASTE_MAP)


def main():
    if sys.argv[1:] == ["realwaste"]:
        download_and_unzip(REALWASTE_URL, REALWASTE_DIR)
        print(load_realwaste()["label"].value_counts().to_string())
        return

    download_and_unzip(TRASHNET_URL, TRASHNET_DIR)
    if SPLITS_CSV.exists():
        print("splits.csv already exists, so it was left unchanged.")
    else:
        photos = list_photos(TRASHNET_DIR, {name: name for name in CLASSES})
        unique = remove_exact_copies(photos)
        print(f"Photos: {len(photos)}, exact copies removed: {len(photos) - len(unique)}")
        split_photos(unique).to_csv(SPLITS_CSV, index=False, lineterminator="\n")
    table = pd.read_csv(SPLITS_CSV)
    print(pd.crosstab(table["label"], table["split"], margins=True).to_string())


if __name__ == "__main__":
    main()
