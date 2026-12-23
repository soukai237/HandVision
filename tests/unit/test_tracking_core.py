"""Tests unitaires des utilitaires de suivi (sanitisation, métadonnées, .env)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import config
from tracking import config as tracking_config
from tracking._utils import sanitize
from tracking.experiment_metadata import (
    artifact_size_bytes,
    environment_metadata,
    training_parameters,
)

pytestmark = pytest.mark.unit


def test_sanitize_never_exposes_raw_arrays_or_binary_blobs():
    image = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    payload = sanitize(
        {
            "image": image,
            "scalar": np.float64(1.5),
            "nan": float("nan"),
            "path": Path("models/final_model.joblib"),
            "blob": b"\x00\x01\x02",
            "nested": {"items": (1, 2, 3)},
            "long_text": "x" * 2000,
        }
    )
    assert payload["image"] == {"type": "ndarray", "shape": [64, 64], "dtype": "uint8"}
    assert payload["scalar"] == 1.5
    assert payload["nan"] == "nan"
    assert payload["path"] == str(Path("models/final_model.joblib"))
    assert payload["blob"] == "<bytes: 3 octets>"
    assert payload["nested"] == {"items": [1, 2, 3]}
    assert len(payload["long_text"]) <= 500
    assert "\x00" not in json.dumps(payload, ensure_ascii=False)
    # Aucune valeur de pixel brute ne doit se retrouver dans la charge utile.
    assert "4032" not in json.dumps(payload)


def test_sanitize_bounds_depth_and_collection_size():
    deep: dict[str, object] = {}
    current = deep
    for _ in range(8):
        child: dict[str, object] = {}
        current["next"] = child
        current = child
    assert isinstance(sanitize(deep), dict)

    many = sanitize(list(range(200)))
    assert len(many) == 50
    assert "profondeur maximale" in json.dumps(sanitize(deep), ensure_ascii=False)


def test_environment_metadata_is_complete_and_serializable():
    metadata = environment_metadata()
    assert metadata["python_version"].startswith("3.11")
    assert metadata["python_implementation"] == "CPython"
    assert metadata["system"]
    assert metadata["packages"]["numpy"] == np.__version__
    assert metadata["packages"]["opencv-python"]
    assert "timestamp_utc" in metadata
    assert metadata["git_commit"] is None or isinstance(metadata["git_commit"], str)
    json.dumps(metadata)


def test_training_parameters_contain_hog_knn_svm_and_protocol():
    parameters = training_parameters()
    assert parameters["classes"] == list(config.CLASSES)
    assert parameters["image_size"] == config.IMAGE_SIZE
    assert parameters["features"]["pixels"]["dimension"] == config.PIXEL_FEATURE_DIM
    assert parameters["features"]["hog"]["dimension"] == config.HOG_FEATURE_DIM
    assert parameters["features"]["hog"]["params"]["orientations"] == config.HOG_ORIENTATIONS
    assert parameters["classifiers"]["knn"] == dict(config.KNN_PARAMS)
    assert parameters["classifiers"]["svm"] == dict(config.SVM_PARAMS)
    assert set(parameters["models"]) == set(config.MODEL_IDS)
    assert parameters["models"]["M4"]["classifier_params"]["C"] == 10.0
    assert parameters["protocol"]["train_participants"] == list(config.TRAIN_PARTICIPANTS)
    assert parameters["protocol"]["test_participants"] == list(config.TEST_PARTICIPANTS)
    assert parameters["protocol"]["final_model_id"] == config.FINAL_MODEL_ID
    json.dumps(parameters)


def test_artifact_size_bytes_returns_none_for_missing_file(tmp_path):
    existing = tmp_path / "artifact.json"
    existing.write_text("{}", encoding="utf-8")
    assert artifact_size_bytes(existing) == existing.stat().st_size
    assert artifact_size_bytes(tmp_path / "absent.json") is None
    assert artifact_size_bytes(tmp_path) is None


def test_dotenv_file_is_loaded_only_when_present(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "COMET_API_KEY=cle-depuis-dotenv\nCOMET_PROJECT_NAME=projet-dotenv\n",
        encoding="utf-8",
    )
    fake_environ: dict[str, str] = {}
    monkeypatch.setattr(os, "environ", fake_environ)
    monkeypatch.setattr(tracking_config, "ENV_FILE", env_file)
    monkeypatch.setattr(tracking_config, "_DOTENV_LOADED", False)

    settings = tracking_config.get_comet_settings()
    assert settings.api_key == "cle-depuis-dotenv"
    assert settings.project_name == "projet-dotenv"
    assert settings.mode == "online"

    # Un chargement ultérieur ne relit pas le fichier (déjà chargé).
    env_file.write_text("COMET_PROJECT_NAME=autre-projet\n", encoding="utf-8")
    again = tracking_config.get_comet_settings()
    assert again.project_name == "projet-dotenv"


def test_dotenv_absence_and_missing_dependency_are_silent(monkeypatch, tmp_path):
    monkeypatch.setattr(tracking_config, "ENV_FILE", tmp_path / "absent.env")
    monkeypatch.setattr(tracking_config, "_DOTENV_LOADED", False)
    assert tracking_config.get_comet_settings(env={}).mode == "disabled"

    env_file = tmp_path / ".env"
    env_file.write_text("COMET_PROJECT_NAME=ignore\n", encoding="utf-8")
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(tracking_config, "ENV_FILE", env_file)
    monkeypatch.setattr(tracking_config, "_DOTENV_LOADED", False)
    monkeypatch.setitem(sys.modules, "dotenv", None)
    # ImportError sur un module None est absorbée : aucun crash.
    settings = tracking_config.get_comet_settings()
    assert settings.project_name == tracking_config.DEFAULT_PROJECT_NAME
    assert settings.mode == "disabled"
