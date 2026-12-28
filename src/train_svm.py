"""Baseline model: an SVM on hand-made colour and texture features.

    python -m src.train_svm
"""
import joblib
import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import local_binary_pattern
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import MODELS_DIR, ROOT, SVM_PATH
from src.data import load_photo, load_split
from src.metrics import save_results


def photo_features(path):
    """Turn one photo into a short list of numbers."""
    image = np.asarray(load_photo(ROOT / path).resize((256, 256)))

    # Colour: how much of each hue, saturation and brightness is in the photo.
    hsv = rgb2hsv(image)
    colour = [np.histogram(hsv[..., channel], bins=16, range=(0, 1), density=True)[0]
              for channel in range(3)]

    # Texture: local binary patterns count tiny edge, corner and flat patterns.
    grey = (rgb2gray(image) * 255).astype(np.uint8)
    texture = []
    for radius in (1, 2, 3):
        points = 8 * radius
        pattern = local_binary_pattern(grey, points, radius, method="uniform")
        texture.append(np.histogram(pattern, bins=points + 2,
                                    range=(0, points + 2), density=True)[0])
    return np.concatenate(colour + texture)


def features_for(photos):
    return np.array(Parallel(n_jobs=-1)(
        delayed(photo_features)(path) for path in photos["path"]))


def main():
    train, test = load_split("train"), load_split("test")
    print("Measuring colour and texture...")
    train_features, test_features = features_for(train), features_for(test)

    # Try a few settings with 5-fold cross-validation, using training photos only.
    search = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
        {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.001, 0.01]},
        scoring="f1_macro", cv=5, n_jobs=-1)
    search.fit(train_features, train["label"])
    print("Best settings:", search.best_params_)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, SVM_PATH)
    save_results("svm_trashnet", "SVM on TrashNet test photos",
                 test["label"], search.predict(test_features))


if __name__ == "__main__":
    main()
