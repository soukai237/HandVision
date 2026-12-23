"""Métadonnées d'environnement et d'expérience pour Comet ML et Opik."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import config

_TRACKED_PACKAGES = (
    "opencv-python",
    "numpy",
    "scikit-image",
    "scikit-learn",
    "matplotlib",
    "joblib",
    "pytest",
    "ruff",
    "comet-ml",
    "opik",
)


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in _TRACKED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _git_commit() -> str | None:
    """Lit le commit local sans lancer de sous-processus (``None`` sans dépôt)."""
    git_dir = config.BASE_DIR / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    try:
        head = head_file.read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref_path = git_dir / head.split(":", 1)[1].strip()
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip() or None
            return None
        return head or None
    except OSError:
        return None


def environment_metadata() -> dict[str, Any]:
    """Retourne un instantané JSON de l'environnement d'exécution."""
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": sys.platform,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "packages": _package_versions(),
        "git_commit": _git_commit(),
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    return value


def _feature_dimension(feature_type: str) -> int:
    if feature_type == "pixels":
        return int(config.PIXEL_FEATURE_DIM)
    if feature_type == "hog":
        return int(config.HOG_FEATURE_DIM)
    raise ValueError(f"Type de caractéristiques inconnu : {feature_type!r}.")


def training_parameters() -> dict[str, Any]:
    """Retourne les hyperparamètres fixes du protocole (HOG, k-NN, SVM, M1-M4)."""
    models: dict[str, dict[str, Any]] = {}
    for model_id in config.MODEL_IDS:
        spec = config.MODEL_SPECS[model_id]
        feature_type = str(spec["feature_type"])
        classifier_type = str(spec["classifier_type"])
        models[model_id] = {
            "name": str(spec["name"]),
            "feature_type": feature_type,
            "feature_dim": _feature_dimension(feature_type),
            "classifier_type": classifier_type,
            "classifier_params": _json_ready(dict(spec["classifier_params"])),  # type: ignore[arg-type]
        }
    return {
        "classes": list(config.CLASSES),
        "image_size": int(config.IMAGE_SIZE),
        "features": {
            "pixels": {
                "dimension": int(config.PIXEL_FEATURE_DIM),
                "normalization": "pixel / 255.0",
            },
            "hog": {
                "dimension": int(config.HOG_FEATURE_DIM),
                "params": _json_ready(dict(config.HOG_PARAMS)),
            },
        },
        "classifiers": {
            "knn": _json_ready(dict(config.KNN_PARAMS)),
            "svm": _json_ready(dict(config.SVM_PARAMS)),
        },
        "models": models,
        "protocol": {
            "train_participants": list(config.TRAIN_PARTICIPANTS),
            "test_participants": list(config.TEST_PARTICIPANTS),
            "final_model_id": config.FINAL_MODEL_ID,
        },
    }


def artifact_size_bytes(path: str | Path) -> int | None:
    """Taille d'un artefact local, ou ``None`` s'il est absent."""
    file_path = Path(path)
    try:
        return file_path.stat().st_size if file_path.is_file() else None
    except OSError:
        return None
