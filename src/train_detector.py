"""Teaches YOLO to find every waste item in a photo, then tests it.

    python -m src.train_detector              use a Colab GPU, it can take an hour or more
    python -m src.train_detector --epochs 1   a quick try, to see that it runs

YOLO already knows how to find everyday things (it was trained on 118,000 photos).
We only teach it our seven kinds of waste. This is called fine-tuning, the same
idea we used for EfficientNet-B0.
"""
import argparse
import json
import shutil

import torch
from ultralytics import YOLO

from src.boxes_data import BOX_CLASSES, prepare
from src.config import MODELS_DIR, RESULTS_DIR, SEED

START_MODEL = "yolo11n.pt"  # n = nano, the smallest one, so it runs without a GPU
PHOTO_SIZE = 416


def train(data, epochs):
    model = YOLO(START_MODEL)
    # mosaic=1.0 glues four photos into one. This makes mixed piles to learn from.
    # The last epochs use normal photos again (close_mosaic).
    model.train(data=str(data), epochs=epochs, imgsz=PHOTO_SIZE, batch=16, seed=SEED,
                mosaic=1.0, close_mosaic=max(1, epochs // 6), cos_lr=True, flipud=0.3,
                project=str(RESULTS_DIR / "detector"), name="run", exist_ok=True,
                device=0 if torch.cuda.is_available() else "cpu")
    return model.trainer.best


def count_test_photos(data):
    test_line = [line for line in data.read_text().splitlines() if line.startswith("test: ")][0]
    place = data.parent / test_line.removeprefix("test: ")
    if place.suffix == ".txt":
        return len(place.read_text().splitlines())
    return len(list(place.glob("*.jpg")))


def test(model, data, name):
    """mAP50 is the usual score for detectors: 1.0 is perfect, 0.0 is useless."""
    scores = model.val(data=str(data), split="test", imgsz=PHOTO_SIZE, plots=True,
                       project=str(RESULTS_DIR / "detector"), name=name, exist_ok=True)
    report = {
        "photos": count_test_photos(data),
        "mAP50": round(float(scores.box.map50), 4),
        "mAP50-95": round(float(scores.box.map), 4),
        "precision": round(float(scores.box.mp), 4),
        "recall": round(float(scores.box.mr), 4),
        "per_class_mAP50": {BOX_CLASSES[number]: round(float(score), 4) for number, score
                            in zip(scores.box.ap_class_index, scores.box.ap50)},
    }
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(name, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    epochs = parser.parse_args().epochs
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    data = prepare()
    best = YOLO(train(data, epochs))
    test(best, data, "detector_all_test")
    test(best, data.with_name("phone.yaml"), "detector_phone_test")
    test(best, data.with_name("mixed.yaml"), "detector_mixed_test")

    # Save it as ONNX, so the app does not need PyTorch.
    saved = best.export(format="onnx", imgsz=PHOTO_SIZE, dynamic=False, simplify=True)
    shutil.copy(saved, MODELS_DIR / "detector.onnx")
    print("Saved", MODELS_DIR / "detector.onnx")


if __name__ == "__main__":
    main()
