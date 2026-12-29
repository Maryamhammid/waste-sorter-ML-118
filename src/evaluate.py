"""Extra tests and error analysis, after both models are trained.

    python -m src.evaluate

Tests both models on RealWaste, checks what the confidence threshold does, and
saves pictures of the most confident mistakes.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.config import CNN_PATH, RESULTS_DIR, ROOT, SVM_PATH, THRESHOLD_JSON
from src.data import load_photo, load_realwaste, load_split
from src.metrics import save_results
from src.model import build_model
from src.train_cnn import names, predict_scores
from src.train_svm import features_for


def threshold_effect(confidences, is_correct, threshold):
    accepted = confidences >= threshold
    return {
        "threshold": threshold,
        "share_answered": round(float(accepted.mean()), 4),
        "accuracy_when_answered": (round(float(is_correct[accepted].mean()), 4)
                                   if accepted.any() else None),
        "accuracy_without_threshold": round(float(is_correct.mean()), 4),
    }


def save_mistakes(name, title, photos, predicted, confidences):
    """Draw the 12 wrong answers that the model was most sure about."""
    table = photos.assign(predicted=predicted, confidence=confidences)
    wrong = table[table["label"] != table["predicted"]]
    wrong = wrong.sort_values("confidence", ascending=False)
    wrong.round({"confidence": 4}).to_csv(
        RESULTS_DIR / f"{name}_mistakes.csv", index=False, lineterminator="\n")

    figure, axes = plt.subplots(3, 4, figsize=(11, 9))
    for axis in axes.flat:
        axis.axis("off")
    for axis, row in zip(axes.flat, wrong.itertuples()):
        axis.imshow(load_photo(ROOT / row.path).resize((256, 192)))
        axis.set_title(f"{row.label}, model said {row.predicted}\n"
                       f"({row.confidence:.0%} sure)", fontsize=9)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / f"{name}_mistakes.png", dpi=110)
    plt.close(figure)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cnn = build_model(pretrained=False)
    cnn.load_state_dict(torch.load(CNN_PATH, map_location="cpu", weights_only=True))
    cnn.to(device)
    threshold = json.loads(THRESHOLD_JSON.read_text())["threshold"]

    effects = {}
    for dataset, photos in (("trashnet", load_split("test")),
                            ("realwaste", load_realwaste())):
        scores = predict_scores(cnn, photos, device)
        predicted, confidences = names(scores), scores.max(axis=1)
        is_correct = photos["label"].to_numpy() == predicted
        effects[dataset] = threshold_effect(confidences, is_correct, threshold)
        save_mistakes(f"cnn_{dataset}", f"Most confident mistakes on {dataset}",
                      photos, predicted, confidences)
        if dataset == "realwaste":
            save_results("cnn_realwaste", "EfficientNet-B0 on RealWaste",
                         photos["label"], predicted)
            svm = joblib.load(SVM_PATH)
            save_results("svm_realwaste", "SVM on RealWaste",
                         photos["label"], svm.predict(features_for(photos)))

    (RESULTS_DIR / "threshold_effect.json").write_text(json.dumps(effects, indent=2) + "\n")
    print(json.dumps(effects, indent=2))


if __name__ == "__main__":
    main()
