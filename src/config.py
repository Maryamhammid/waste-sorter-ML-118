"""Settings that every other file shares."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRASHNET_DIR = DATA_DIR / "trashnet"
REALWASTE_DIR = DATA_DIR / "realwaste"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SPLITS_CSV = ROOT / "splits.csv"
RULES_JSON = ROOT / "rules.json"

SVM_PATH = MODELS_DIR / "svm.joblib"
CNN_PATH = MODELS_DIR / "efficientnet_b0.pt"
THRESHOLD_JSON = MODELS_DIR / "threshold.json"

# The order matters: class number 0 is cardboard, 1 is glass, and so on.
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

SEED = 42
IMAGE_SIZE = 224
