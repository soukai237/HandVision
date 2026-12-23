"""Configuration centrale du projet de reconnaissance de gestes de la main.

Toutes les chemins sont relatifs au dossier contenant ce fichier afin que le
projet reste portable (Windows, Linux, macOS). Les paramètres de la chaîne de
traitement, des caractéristiques, des modèles et de la collecte sont regroupés
ici pour être partagés par l'ensemble des modules.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Arborescence du projet
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Acquisition vidéo et région d'intérêt (ROI)
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ROI de 300 x 300 pixels centrée dans une image 640 x 480 : (x, y, largeur, hauteur)
ROI_X = 170
ROI_Y = 90
ROI_WIDTH = 300
ROI_HEIGHT = 300
ROI: tuple[int, int, int, int] = (ROI_X, ROI_Y, ROI_WIDTH, ROI_HEIGHT)

# ---------------------------------------------------------------------------
# Prétraitement, segmentation et normalisation
# ---------------------------------------------------------------------------
# Paramètres initiaux retenus (les valeurs 3 x 3 / 5 x 5 et T = 15 / 30 / 50
# restent configurables dans les fonctions de preprocessing.py).
GAUSSIAN_KERNEL = 5
THRESHOLD = 30
MORPH_KERNEL = 3
MIN_CONTOUR_AREA = 1000.0

# Contrôle qualité utilisé lors de la collecte du dataset.
IMAGE_SIZE = 64
MIN_SILHOUETTE_FILL = 0.03
MAX_SILHOUETTE_FILL = 0.90  # relevé (0,85 -> 0,90) : un poing coupé au poignet est très compact
CLIP_MARGIN_PX = 2
NEAR_DUPLICATE_IOU = 0.96
NEAR_DUPLICATE_HISTORY = 20
AUTO_CAPTURE_INTERVAL_S = 0.6

# Coupe de l'avant-bras au poignet (orientation libre du bras).
# Tous les seuils sont relatifs au rayon de la paume (plus grand cercle inscrit),
# donc indépendants de la distance à la caméra.
WRIST_CUT_FACTOR = 1.4  # position de la coupe : 1,4 x rayon derrière le centre de la paume
WRIST_CONTACT_MIN = 0.5  # largeur de contact au bord / diamètre de la paume : minimum
WRIST_CONTACT_MAX = 2.2  # idem : maximum (un bras en coin diagonal donne un contact plus large)

# ---------------------------------------------------------------------------
# Classes, commandes et participants
# ---------------------------------------------------------------------------
CLASSES: tuple[str, ...] = (
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up",
)
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}

# Commandes associées (le libellé est affiché tel quel dans le rapport ;
# l'interface OpenCV utilise une version sans accent via ui.to_ascii).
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

# ---------------------------------------------------------------------------
# Caractéristiques
# ---------------------------------------------------------------------------
PIXEL_FEATURE_DIM = IMAGE_SIZE * IMAGE_SIZE  # 4096
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
HOG_FEATURE_DIM = 1764  # 7 x 7 blocs x 4 cellules x 9 orientations

HOG_PARAMS: dict[str, object] = {
    "orientations": HOG_ORIENTATIONS,
    "pixels_per_cell": HOG_PIXELS_PER_CELL,
    "cells_per_block": HOG_CELLS_PER_BLOCK,
    "block_norm": HOG_BLOCK_NORM,
}

# ---------------------------------------------------------------------------
# Modèles et paramètres fixes (aucun réglage sur le participant de test)
# ---------------------------------------------------------------------------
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
    """Retourne le nom de base (sans extension) des fichiers d'un modèle."""
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Identifiant de modèle inconnu : {model_id!r}")
    spec = MODEL_SPECS[model_id]
    return f"{model_id}_{spec['feature_type']}_{spec['classifier_type']}"


def model_paths(model_id: str, models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:
    """Retourne (chemin_joblib, chemin_metadata_json) pour un modèle donné."""
    stem = model_file_stem(model_id)
    return models_dir / f"{stem}.joblib", models_dir / f"{stem}.json"


def final_model_paths(models_dir: Path = MODELS_DIR) -> tuple[Path, Path]:
    """Retourne (chemin_joblib, chemin_metadata_json) du modèle final M4."""
    return models_dir / "final_model.joblib", models_dir / "final_model.json"


# ---------------------------------------------------------------------------
# Stabilisation, interface et tests
# ---------------------------------------------------------------------------
STABILIZATION_WINDOW = 5
STABILIZATION_MIN_VOTES = 3
FPS_WINDOW = 30
APP_WINDOW_NAME = "Reconnaissance de gestes - Application"
COLLECT_WINDOW_NAME = "Collecte du dataset"

# Clés OpenCV utilisées dans l'application et la collecte.
KEY_QUIT = "q"
KEY_CALIBRATE = "b"
KEY_SAVE = "s"
KEY_AUTO = "a"
KEY_CAPTURE = "c"
