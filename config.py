from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FEATURES_DIR = RESULTS_DIR / "features"
FIGURES_DIR = RESULTS_DIR / "figures"
CONFUSION_MATRICES_DIR = RESULTS_DIR / "confusion_matrices"
METRICS_DIR = RESULTS_DIR / "metrics"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
REPORTS_DIR = BASE_DIR / "reports"


CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

ROI_X = 170
ROI_Y = 90
ROI_WIDTH = 300
ROI_HEIGHT = 300
ROI: tuple[int, int, int, int] = (ROI_X, ROI_Y, ROI_WIDTH, ROI_HEIGHT)

GAUSSIAN_KERNEL = 5
THRESHOLD = 30
MORPH_KERNEL = 3
MIN_CONTOUR_AREA = 1000.0

IMAGE_SIZE = 64
MIN_SILHOUETTE_FILL = 0.03
MAX_SILHOUETTE_FILL = 0.90
CLIP_MARGIN_PX = 2
NEAR_DUPLICATE_IOU = 0.96
NEAR_DUPLICATE_HISTORY = 20
AUTO_CAPTURE_INTERVAL_S = 0.6

WRIST_CUT_FACTOR = 1.4
WRIST_CONTACT_MIN = 0.5
WRIST_CONTACT_MAX = 2.2

CLASSES: tuple[str, ...] = (
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up",
)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}

GESTURE_COMMANDS: dict[str, str] = {
    "fist": "Pause",
    "one_finger": "Sélectionner",
    "two_fingers": "Suivant",
    "open_hand": "Lecture",
    "thumbs_up": "Valider",
}

PARTICIPANTS: tuple[str, ...] = (
    "participant_01",
    "participant_02",
    "participant_03",
)
TRAIN_PARTICIPANTS: tuple[str, ...] = ("participant_01", "participant_02")
TEST_PARTICIPANTS: tuple[str, ...] = ("participant_03",)

TARGET_IMAGES_PER_GESTURE = 50
MIN_SESSIONS_PER_PARTICIPANT = 2
CLASS_COUNT_TOLERANCE = 10
EXPECTED_TOTAL_IMAGES = len(PARTICIPANTS) * len(CLASSES) * TARGET_IMAGES_PER_GESTURE

PIXEL_FEATURE_DIM = IMAGE_SIZE * IMAGE_SIZE
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
HOG_FEATURE_DIM = 1764

HOG_PARAMS: dict[str, object] = {
    "orientations": HOG_ORIENTATIONS,
    "pixels_per_cell": HOG_PIXELS_PER_CELL,
    "cells_per_block": HOG_CELLS_PER_BLOCK,
    "block_norm": HOG_BLOCK_NORM,
}

KNN_PARAMS: dict[str, object] = {"n_neighbors": 5}
SVM_PARAMS: dict[str, object] = {
    "kernel": "rbf",
    "C": 10.0,
    "gamma": "scale",
}

MODEL_IDS: tuple[str, ...] = ("M1", "M2", "M3", "M4")
FINAL_MODEL_ID = "M4"

MODEL_SPECS: dict[str, dict[str, object]] = {
    "M1": {
        "name": "Pixels bruts + k-NN",
        "feature_type": "pixels",
        "classifier_type": "knn",
        "classifier_params": dict(KNN_PARAMS),
    },
    "M2": {
        "name": "Pixels bruts + SVM (RBF)",
        "feature_type": "pixels",
        "classifier_type": "svm",
        "classifier_params": dict(SVM_PARAMS),
    },
    "M3": {
        "name": "HOG + k-NN",
        "feature_type": "hog",
        "classifier_type": "knn",
        "classifier_params": dict(KNN_PARAMS),
    },
    "M4": {
        "name": "HOG + SVM (RBF)",
        "feature_type": "hog",
        "classifier_type": "svm",
        "classifier_params": dict(SVM_PARAMS),
    },
}


def model_file_stem(model_id: str) -> str:

    if model_id not in MODEL_SPECS:
        raise ValueError(f"Identifiant de modèle inconnu : {model_id!r}")
    spec = MODEL_SPECS[model_id]
    return f"{model_id}_{spec['feature_type']}_{spec['classifier_type']}"


def model_paths(model_id: str, models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:

    stem = model_file_stem(model_id)
    return models_dir / f"{stem}.joblib", models_dir / f"{stem}.json"


def final_model_paths(models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:

    return models_dir / "final_model.joblib", models_dir / "final_model.json"


STABILIZATION_WINDOW = 5
STABILIZATION_MIN_VOTES = 3
FPS_WINDOW = 30
APP_WINDOW_NAME = "Reconnaissance de gestes - Application"
COLLECT_WINDOW_NAME = "Collecte du dataset"

KEY_QUIT = "q"
KEY_CALIBRATE = "b"
KEY_SAVE = "s"
KEY_AUTO = "a"
KEY_CAPTURE = "c"
