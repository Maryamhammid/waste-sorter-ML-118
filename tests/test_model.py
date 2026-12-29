"""Checks for the main model and the confidence threshold. Run: python -m pytest"""
import numpy as np
from PIL import Image

from src.config import CLASSES
from src.model import build_model, test_transform as photo_to_numbers
from src.train_cnn import choose_threshold


def test_model_gives_six_scores():
    batch = photo_to_numbers(Image.new("RGB", (300, 200), "red")).unsqueeze(0)
    assert build_model(pretrained=False).eval()(batch).shape == (1, len(CLASSES))


def test_threshold_is_the_lowest_that_reaches_the_target():
    confidences = np.array([0.42, 0.47, 0.62, 0.9, 0.95])
    is_correct = np.array([False, False, True, True, True])
    assert choose_threshold(confidences, is_correct) == 0.5


def test_threshold_when_the_target_is_never_reached():
    confidences = np.array([0.42, 0.62, 0.62, 0.97, 0.97])
    is_correct = np.array([False, True, False, True, False])
    assert choose_threshold(confidences, is_correct) == 0.45
