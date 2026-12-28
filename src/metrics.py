"""Score predictions and save the results, in the same way for both models."""
import json

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)

from src.config import CLASSES, RESULTS_DIR


def save_results(name, title, true_labels, predicted_labels):
    """Write results/<name>.json and a confusion matrix picture."""
    RESULTS_DIR.mkdir(exist_ok=True)
    report = classification_report(true_labels, predicted_labels, labels=CLASSES,
                                   output_dict=True, zero_division=0)
    results = {
        "photos": len(true_labels),
        "accuracy": round(accuracy_score(true_labels, predicted_labels), 4),
        "macro_f1": round(f1_score(true_labels, predicted_labels, labels=CLASSES,
                                   average="macro", zero_division=0), 4),
        "per_class": {
            label: {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
                "photos": int(report[label]["support"]),
            } for label in CLASSES
        },
    }
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")

    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(
        true_labels, predicted_labels, labels=CLASSES, cmap="Blues",
        xticks_rotation=45, colorbar=False, ax=axis)
    axis.set(title=title, xlabel="Model said", ylabel="Really was")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / f"{name}_confusion.png", dpi=150)
    plt.close(figure)

    print(f"{title}: accuracy {results['accuracy']:.3f}, macro F1 {results['macro_f1']:.3f}")
    return results
