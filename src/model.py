"""The main model: EfficientNet-B0, and how to use it on one photo."""
import json

import torch
from torch import nn
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.config import CLASSES, CNN_PATH, IMAGE_SIZE, THRESHOLD_JSON

# The same colour scaling that was used when the network was first trained.
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# For testing and for the app: resize only, so no part of the item is cut off.
test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(pretrained):
    """EfficientNet-B0 with its last layer replaced by one for our 6 classes."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    inputs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(inputs, len(CLASSES))
    return model


class WasteClassifier:
    """Loads the trained model once, then names the material in a photo."""

    def __init__(self):
        if not CNN_PATH.exists() or not THRESHOLD_JSON.exists():
            raise FileNotFoundError(
                "The trained model is missing. Run: python -m src.train_cnn")
        self.model = build_model(pretrained=False)
        self.model.load_state_dict(
            torch.load(CNN_PATH, map_location="cpu", weights_only=True))
        self.model.eval()
        self.threshold = json.loads(THRESHOLD_JSON.read_text())["threshold"]

    @torch.inference_mode()
    def classify(self, image):
        """Return the material, the confidence (0 to 1) and all six scores."""
        batch = test_transform(image.convert("RGB")).unsqueeze(0)
        scores = self.model(batch).softmax(dim=1)[0].tolist()
        by_class = dict(zip(CLASSES, scores))
        material = max(by_class, key=by_class.get)
        return {
            "material": material,
            "confidence": by_class[material],
            "is_confident": by_class[material] >= self.threshold,
            "scores": by_class,
        }
