"""Main model: fine-tune EfficientNet-B0, then choose the confidence threshold.

    python -m src.train_cnn

Stage 1: only the new last layer learns; the rest keeps its ImageNet knowledge.
Stage 2: the last blocks are unfrozen and learn slowly too. The early blocks
         stay frozen because they detect general things such as edges.
"""
import copy
import json

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (CLASSES, CNN_PATH, IMAGE_SIZE, MODELS_DIR, RESULTS_DIR,
                        ROOT, SEED, THRESHOLD_JSON)
from src.data import load_photo, load_split
from src.metrics import save_results
from src.model import MEAN, STD, build_model, test_transform

BATCH_SIZE = 32
STAGE_1_EPOCHS, STAGE_1_RATE = 5, 1e-3
STAGE_2_EPOCHS, STAGE_2_RATE = 15, 1e-4
FIRST_UNFROZEN_BLOCK = 5  # EfficientNet-B0 has blocks 0 to 8
TARGET_ACCURACY = 0.95    # wanted among the answers the app does not reject

# Small random changes, so the model sees a slightly different photo each time.
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class PhotoDataset(Dataset):
    def __init__(self, photos, transform):
        self.paths = photos["path"].tolist()
        self.labels = [CLASSES.index(label) for label in photos["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return self.transform(load_photo(ROOT / self.paths[index])), self.labels[index]


def predict_scores(model, photos, device):
    """Return one row of six class scores for each photo."""
    model.eval()
    loader = DataLoader(PhotoDataset(photos, test_transform), batch_size=64, num_workers=2)
    with torch.inference_mode():
        rows = [model(images.to(device)).softmax(dim=1).cpu() for images, _ in loader]
    return torch.cat(rows).numpy()


def names(scores):
    return [CLASSES[index] for index in scores.argmax(axis=1)]


def train_one_epoch(model, loader, loss_function, optimizer, device):
    # Frozen blocks stay in eval mode, so their stored averages do not change.
    model.eval()
    model.classifier.train()
    for block in model.features:
        if all(weight.requires_grad for weight in block.parameters()):
            block.train()

    total = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_function(model(images), labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
    return total / len(loader.dataset)


def choose_threshold(confidences, is_correct):
    """Lowest threshold at which accepted answers reach TARGET_ACCURACY.

    Uses validation photos only. If no threshold reaches the target, it returns
    the one with the best accuracy among accepted answers.
    """
    best_accuracy, best_threshold = 0.0, 0.40
    for threshold in np.arange(0.40, 0.96, 0.05):
        accepted = confidences >= threshold
        if not accepted.any():
            break
        accuracy = is_correct[accepted].mean()
        if accuracy >= TARGET_ACCURACY:
            return round(float(threshold), 2)
        if accuracy > best_accuracy:
            best_accuracy, best_threshold = accuracy, threshold
    return round(float(best_threshold), 2)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on:", device)

    train, val, test = (load_split(name) for name in ("train", "val", "test"))
    loader = DataLoader(PhotoDataset(train, train_transform), batch_size=BATCH_SIZE,
                        shuffle=True, num_workers=4)
    model = build_model(pretrained=True).to(device)

    # "trash" has far fewer photos, so a mistake on it counts for more.
    counts = train["label"].value_counts()
    weights = [len(train) / (len(CLASSES) * counts[label]) for label in CLASSES]
    loss_function = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device))

    history, best_score, best_weights = [], -1.0, None

    def run_stage(stage, epochs, rate):
        nonlocal best_score, best_weights
        trainable = [weight for weight in model.parameters() if weight.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=rate, weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        for epoch in range(1, epochs + 1):
            loss = train_one_epoch(model, loader, loss_function, optimizer, device)
            schedule.step()
            score = f1_score(val["label"], names(predict_scores(model, val, device)),
                             average="macro")
            history.append({"stage": stage, "epoch": epoch, "train_loss": round(loss, 4),
                            "val_macro_f1": round(float(score), 4)})
            print(history[-1], flush=True)
            if score > best_score:  # keep the version that is best on validation
                best_score, best_weights = score, copy.deepcopy(model.state_dict())

    for weight in model.features.parameters():
        weight.requires_grad = False
    run_stage(1, STAGE_1_EPOCHS, STAGE_1_RATE)

    for weight in model.features[FIRST_UNFROZEN_BLOCK:].parameters():
        weight.requires_grad = True
    run_stage(2, STAGE_2_EPOCHS, STAGE_2_RATE)

    model.load_state_dict(best_weights)
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({key: value.cpu() for key, value in best_weights.items()}, CNN_PATH)

    val_scores = predict_scores(model, val, device)
    threshold = choose_threshold(
        val_scores.max(axis=1), np.array(names(val_scores)) == val["label"].to_numpy())
    THRESHOLD_JSON.write_text(json.dumps({"threshold": threshold}) + "\n")
    print("Confidence threshold:", threshold)

    save_results("cnn_trashnet", "EfficientNet-B0 on TrashNet test photos",
                 test["label"], names(predict_scores(model, test, device)))
    (RESULTS_DIR / "cnn_history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
