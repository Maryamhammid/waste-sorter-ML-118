"""Finds every waste item in a photo with our trained YOLO model.

The classifier (model.py) gives one answer for the whole photo. The detector gives
a list: for each item a box, a material and a score. It runs without PyTorch.
"""
import numpy as np
import onnxruntime
from PIL import Image, ImageDraw, ImageFont

from src.config import MODELS_DIR

# The same order as BOX_CLASSES in src/boxes_data.py, where the model was trained.
BOX_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "food", "battery"]
COLOURS = dict(zip(BOX_CLASSES, ["#b45309", "#0891b2", "#64748b", "#ca8a04",
                                 "#dc2626", "#16a34a", "#9333ea"]))
SIZE = 416        # the photo size used in training
MIN_SCORE = 0.20  # boxes below this are ignored (chosen on the validation photos)
MAX_OVERLAP = 0.5


class WasteDetector:
    def __init__(self, path=MODELS_DIR / "detector.onnx"):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1  # the free server has less than one CPU
        options.enable_cpu_mem_arena = False
        self.model = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"])

    def find(self, image, min_score=MIN_SCORE):
        """Return [{"material", "score", "box"}], the surest item first."""
        # Shrink the photo to fit a 416 x 416 grey square, so nothing is stretched.
        scale = SIZE / max(image.size)
        width, height = (max(1, round(side * scale)) for side in image.size)
        left, top = (SIZE - width) // 2, (SIZE - height) // 2
        square = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
        square.paste(image.convert("RGB").resize((width, height),
                                                 Image.Resampling.BILINEAR), (left, top))
        pixels = np.asarray(square, dtype=np.float32).transpose(2, 0, 1)[None] / 255

        # One row per possible box: centre x, centre y, width, height, seven scores.
        rows = self.model.run(None, {self.model.get_inputs()[0].name: pixels})[0][0].T
        scores = rows[:, 4:].max(axis=1)
        rows, scores = rows[scores >= min_score], scores[scores >= min_score]
        corners = np.concatenate([rows[:, :2] - rows[:, 2:4] / 2,
                                  rows[:, :2] + rows[:, 2:4] / 2], axis=1)
        corners = (corners - [left, top, left, top]) / scale
        corners = corners.clip(0, [*image.size, *image.size])

        found = []
        for n in np.argsort(-scores):
            # YOLO often draws many boxes on one item. Keep only the best one.
            if all(overlap(corners[n], item["box"]) < MAX_OVERLAP for item in found):
                found.append({"material": BOX_CLASSES[int(rows[n, 4:].argmax())],
                              "score": float(scores[n]), "box": corners[n].tolist()})
        return without_lids(found)


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def shared_area(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def overlap(a, b):
    """How much two boxes cover each other: 0 = not at all, 1 = the same box."""
    shared = shared_area(a, b)
    return shared / max(area(a) + area(b) - shared, 1e-9)


def without_lids(found):
    """Drop a small box that sits inside a bottle or jar: it is the lid or label."""
    def is_lid(item):
        return item["material"] in ("metal", "plastic", "paper") and any(
            other is not item and other["material"] in ("glass", "plastic")
            and area(item["box"]) < 0.3 * area(other["box"])
            and shared_area(item["box"], other["box"]) > 0.7 * area(item["box"])
            for other in found)
    return [item for item in found if not is_lid(item)]


def draw_boxes(image, found):
    """Return a copy of the photo with a coloured, named box around each item."""
    picture = image.convert("RGB")
    pen = ImageDraw.Draw(picture)
    size = max(12, max(picture.size) // 35)
    font = ImageFont.load_default(size)
    for item in found:
        left, top, right, bottom = item["box"]
        colour = COLOURS[item["material"]]
        pen.rectangle([left, top, right, bottom], outline=colour, width=max(2, size // 6))
        text = f"{item['material']} {item['score']:.0%}"
        label_top = max(0, top - size * 1.3)
        end = pen.textlength(text, font=font)
        pen.rectangle([left, label_top, left + end + 8, label_top + size * 1.3], fill=colour)
        pen.text((left + 4, label_top), text, fill="white", font=font)
    return picture
