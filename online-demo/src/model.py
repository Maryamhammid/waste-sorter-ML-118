"""Uses our trained EfficientNet-B0 without PyTorch, so it fits a small free server.

The model was trained in the main project with PyTorch, then saved as an ONNX file.
ONNX is a common format for trained models. The numbers inside are the same.
"""
import json

import numpy as np
import onnxruntime
from PIL import Image

from src.config import CLASSES, IMAGE_SIZE, MODELS_DIR, THRESHOLD_JSON

# The same colour scaling that was used in training.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class WasteClassifier:
    """Loads the trained model once, then names the material in a photo."""

    def __init__(self):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1  # the free server has less than one CPU
        options.enable_cpu_mem_arena = False  # give memory back after each photo
        self.model = onnxruntime.InferenceSession(
            str(MODELS_DIR / "efficientnet_b0.onnx"), options,
            providers=["CPUExecutionProvider"])
        self.threshold = json.loads(THRESHOLD_JSON.read_text())["threshold"]

    def classify(self, image):
        """Return the material, the confidence (0 to 1) and all six scores."""
        small = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        pixels = (np.asarray(small, dtype=np.float32) / 255 - MEAN) / STD
        batch = pixels.transpose(2, 0, 1)[None]
        raw = self.model.run(None, {"photo": batch})[0][0]
        scores = np.exp(raw - raw.max())
        scores = (scores / scores.sum()).tolist()
        by_class = dict(zip(CLASSES, scores))
        material = max(by_class, key=by_class.get)
        return {
            "material": material,
            "confidence": by_class[material],
            "is_confident": by_class[material] >= self.threshold,
            "scores": by_class,
        }
