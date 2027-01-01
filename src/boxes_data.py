"""Downloads photos with boxes drawn around the waste, and prepares them for YOLO.

    python -m src.boxes_data

TrashNet has one item per photo and no boxes, so it cannot teach a model to find
many items. These three public datasets can:

  1. Garbage Classification 3 (Roboflow, CC BY 4.0): 10,464 web photos.
  2. Bower waste annotations (Bower, MIT): phone photos taken in real homes.
  3. TACO (Proenca and Simoes, 2020): 1,500 photos of real litter, often many kinds
     in one photo. For non-commercial use only, so fine for a class project.
"""
import collections
import io
import json
import random
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image, ImageOps

from src.config import DATA_DIR, SEED

HUB = "https://huggingface.co/datasets/"
GARBAGE_URL = HUB + "keremberke/garbage-object-detection/resolve/main/data/{}.zip"
BOWER_URL = HUB + ("BowerApp/bower-waste-annotations/resolve/main/data/"
                   "train-00000-of-00001.parquet")
TACO_URL = HUB + "pictograph/taco/resolve/main/train/"
RAW_DIR = DATA_DIR / "boxes-raw"
YOLO_DIR = DATA_DIR / "boxes"

# The order matters: class number 0 is cardboard, 1 is glass, and so on.
BOX_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "food", "battery"]
MAX_FOOD_PHOTOS = 1200  # there are far more food photos than anything else
SHARE_FOR_VAL, SHARE_FOR_TEST = 0.1, 0.15

BOWER_NAMES = {
    "Fiber - Cardboard / Paper Packaging": "cardboard", "Fiber - Paper": "paper",
    "Glass - Coloured": "glass", "Glass - Non-coloured": "glass", "Metal": "metal",
    "Plastic - Hard": "plastic", "Plastic - Soft": "plastic", "Plastic - Other": "plastic",
    "Electronic Waste": "battery",
}
CARTONS = {"Gable Top Carton", "Aseptic Flat Top Carton"}

TACO_NAMES = {
    "cardboard": ["Corrugated carton", "Drink carton", "Egg carton", "Meal carton",
                  "Other carton", "Pizza box", "Toilet tube"],
    "glass": ["Broken glass", "Glass bottle", "Glass cup", "Glass jar"],
    "metal": ["Aerosol", "Aluminium foil", "Drink can", "Food Can", "Metal bottle cap",
              "Metal lid", "Pop tab", "Scrap metal"],
    "paper": ["Magazine paper", "Normal paper", "Paper bag", "Paper cup", "Paper straw",
              "Tissues", "Wrapping paper"],
    "plastic": ["Clear plastic bottle", "Crisp packet", "Disposable food container",
                "Disposable plastic cup", "Foam cup", "Foam food container", "Garbage bag",
                "Other plastic", "Other plastic bottle", "Other plastic container",
                "Other plastic cup", "Other plastic wrapper", "Plastic bottle cap",
                "Plastic film", "Plastic glooves", "Plastic lid", "Plastic straw",
                "Plastic utensils", "Polypropylene bag", "Single-use carrier bag",
                "Six pack rings", "Spread tub", "Squeezable tube", "Styrofoam piece",
                "Tupperware"],
    "food": ["Food waste"],
    "battery": ["Battery"],
}
TACO_CLASS = {name: ours for ours, names in TACO_NAMES.items() for name in names}


def bower_class(material, item):
    """Our class for one Bower label, or None if we have no class for it."""
    if item == "Battery":
        return "battery"
    if item in CARTONS:
        return "cardboard"  # rules.json has the drink carton under cardboard
    return BOWER_NAMES.get(material)


def yolo_line(name, left, top, right, bottom, width, height):
    """YOLO wants: class number, box centre and box size, all as parts of 1."""
    left, right = (min(max(x / width, 0), 1) for x in (left, right))
    top, bottom = (min(max(y / height, 0), 1) for y in (top, bottom))
    if right <= left or bottom <= top:
        return None
    return (f"{BOX_CLASSES.index(name)} {(left + right) / 2:.5f} {(top + bottom) / 2:.5f} "
            f"{right - left:.5f} {bottom - top:.5f}")


def fingerprint(image):
    """A short code that is the same for copies of a photo, even turned or flipped."""
    small = image.convert("L").resize((9, 9), Image.Resampling.BILINEAR)
    codes = []
    for turn in range(4):
        turned = small.rotate(90 * turn)
        for version in (turned, turned.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
            p = list(version.tobytes())
            codes.append("".join("1" if p[9 * y + x] > p[9 * y + x + 1] else "0"
                                 for y in range(9) for x in range(8)))
    return min(codes)


def download(url, path):
    if not path.exists():
        print("Downloading", url)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(url) as web, open(part, "wb") as file:
            shutil.copyfileobj(web, file)
        part.rename(path)
    return path


def garbage_photos():
    """Yield (name, photo, lines) for each photo of Garbage Classification 3."""
    for part in ("train", "valid", "test"):
        with zipfile.ZipFile(download(GARBAGE_URL.format(part), RAW_DIR / f"{part}.zip")) as z:
            notes = json.loads(z.read("_annotations.coco.json"))
            names = {c["id"]: c["name"].replace("biodegradable", "food")
                     for c in notes["categories"]}
            boxes = collections.defaultdict(list)
            for note in notes["annotations"]:
                boxes[note["image_id"]].append(note)
            for photo in notes["images"]:
                lines = []
                for note in boxes[photo["id"]]:
                    x, y, w, h = note["bbox"]
                    lines.append(yolo_line(names[note["category_id"]], x, y, x + w, y + h,
                                           photo["width"], photo["height"]))
                yield "web_" + photo["file_name"].split("_")[0], z.read(photo["file_name"]), lines


def bower_photos():
    table = pd.read_parquet(download(BOWER_URL, RAW_DIR / "bower.parquet"))
    for number, (_, rows) in enumerate(table.groupby("image_id")):
        names = [bower_class(m, o) for m, o in zip(rows.material, rows.object)]
        if None in names:
            continue  # an item we have no class for would confuse the training
        data = rows.image.iloc[0]["bytes"]
        width, height = Image.open(io.BytesIO(data)).size
        lines = [yolo_line(name, r.x1, r.y1, r.x2, r.y2, width, height)
                 for name, r in zip(names, rows.itertuples())]
        yield f"phone_{number}", data, lines


def small_taco_photo(name):
    """Download one TACO photo, turn it the right way up and shrink it to 1024 pixels."""
    path = RAW_DIR / "taco" / name.lower()
    if not path.exists():
        for wait in (5, 15, 45, 90, 180, None):
            try:
                with urllib.request.urlopen(TACO_URL + name, timeout=60) as web:
                    photo = ImageOps.exif_transpose(Image.open(io.BytesIO(web.read())))
                break
            except (urllib.error.URLError, OSError):  # the site asks us to slow down
                if wait is None:
                    raise
                time.sleep(wait)
        full_size = photo.size
        photo = photo.convert("RGB")
        photo.thumbnail((1024, 1024))
        photo.info.clear()
        photo.save(path, quality=92, comment="{} {}".format(*full_size))
    return path


def taco_photos():
    (RAW_DIR / "taco").mkdir(parents=True, exist_ok=True)
    notes = download(TACO_URL + "metadata.jsonl", RAW_DIR / "taco.jsonl").read_text()
    notes = [json.loads(line) for line in notes.splitlines()]
    with ThreadPoolExecutor(8) as workers:
        paths = list(workers.map(small_taco_photo, [note["file_name"] for note in notes]))
    for number, (note, path) in enumerate(zip(notes, paths)):
        width, height = map(int, Image.open(path).info["comment"].split())
        lines = []
        for name, (x, y, w, h) in zip(note["objects"]["category_names"],
                                      note["objects"]["bbox"]):
            # Skip things we have no class for, and pieces too small to see.
            if name in TACO_CLASS and max(w / width, h / height) > 0.02:
                lines.append(yolo_line(TACO_CLASS[name], x, y, x + w, y + h, width, height))
        yield f"litter_{number}", path.read_bytes(), lines


def harder_tests():
    """Two smaller test lists that are closer to what our users will send."""
    phone, piles = [], []
    for path in sorted((YOLO_DIR / "images" / "test").glob("*.jpg")):
        labels = (YOLO_DIR / "labels" / "test" / f"{path.stem}.txt").read_text().splitlines()
        if path.name.startswith("phone_"):
            phone.append(str(path))
        if len({line.split()[0] for line in labels}) > 1:
            piles.append(str(path))  # two or more kinds of waste in one photo
    (YOLO_DIR / "phone-test.txt").write_text("\n".join(phone))
    (YOLO_DIR / "mixed-test.txt").write_text("\n".join(piles))
    return {"phone": "phone-test.txt", "mixed": "mixed-test.txt"}


def prepare():
    if (YOLO_DIR / "data.yaml").exists():
        return YOLO_DIR / "data.yaml"
    shutil.rmtree(YOLO_DIR, ignore_errors=True)
    for split in ("train", "val", "test"):
        (YOLO_DIR / "images" / split).mkdir(parents=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True)

    # Copies of one photo must stay in one split, or the test would be unfair.
    groups = collections.defaultdict(list)
    food_photos = 0
    for source in (garbage_photos(), bower_photos(), taco_photos()):
        for name, data, lines in source:
            lines = [line for line in lines if line]
            if not lines:
                continue
            if all(line.startswith("5 ") for line in lines):
                food_photos += 1
                if food_photos > MAX_FOOD_PHOTOS:
                    continue
            code = fingerprint(Image.open(io.BytesIO(data)))
            groups[name.split("_")[0], code].append((name, data, lines))

    chooser = random.Random(SEED)
    counts = collections.Counter()
    for (source, _), photos in sorted(groups.items(), key=lambda group: group[0]):
        dice = chooser.random()
        split = ("test" if dice < SHARE_FOR_TEST else
                 "val" if dice < SHARE_FOR_TEST + SHARE_FOR_VAL else "train")
        for name, data, lines in photos[:1] if split != "train" else photos:
            Image.open(io.BytesIO(data)).convert("RGB").save(
                YOLO_DIR / "images" / split / f"{name}.jpg", quality=92)
            (YOLO_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
            counts[split, source] += 1
    print(dict(counts))

    names = "\n".join(f"  {n}: {name}" for n, name in enumerate(BOX_CLASSES))
    for name, test in {"data": "images/test", **harder_tests()}.items():
        (YOLO_DIR / f"{name}.yaml").write_text(
            f"path: {YOLO_DIR}\ntrain: images/train\nval: images/val\ntest: {test}\n"
            f"names:\n{names}\n")
    return YOLO_DIR / "data.yaml"


if __name__ == "__main__":
    print("Ready:", prepare())
