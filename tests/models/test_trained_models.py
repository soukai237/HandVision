"""Tests des modèles réels entraînés, strictement en lecture seule.

Les tests sont ignorés avec un message explicite si les artefacts de production
(``models/*.joblib`` et ``models/*.json``) ne sont pas présents dans le dépôt.
Aucun fichier de ``models/``, ``dataset/`` ou ``results/`` n'est jamais modifié.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import config
import features
import train
from conftest import synthetic_silhouette

pytestmark = pytest.mark.models


def _missing_artifacts() -> list[str]:
    missing: list[str] = []
    for model_id in config.MODEL_IDS:
        for path in config.model_paths(model_id):
            if not path.is_file():
                missing.append(str(path.relative_to(config.BASE_DIR)))
    for path in config.final_model_paths():
        if not path.is_file():
            missing.append(str(path.relative_to(config.BASE_DIR)))
    return missing


@pytest.fixture(scope="module")
def real_models_dir() -> Path:
    missing = _missing_artifacts()
    if missing:
        pytest.skip("Artefacts de modèles réels absents (lecture seule) : " + ", ".join(missing))
    return config.MODELS_DIR


@pytest.mark.parametrize("model_id", config.MODEL_IDS)
def test_real_model_loads_with_consistent_metadata_and_is_read_only(real_models_dir, model_id):
    joblib_path, metadata_path = config.model_paths(model_id, real_models_dir)
    assert joblib_path.is_file() and metadata_path.is_file()
    assert joblib_path.stat().st_size > 0
    before = {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in real_models_dir.iterdir()
        if path.is_file()
    }

    estimator, metadata = train.load_model_with_metadata(joblib_path, metadata_path)
    spec = config.MODEL_SPECS[model_id]
    expected_dim = (
        config.PIXEL_FEATURE_DIM if spec["feature_type"] == "pixels" else config.HOG_FEATURE_DIM
    )
    assert hasattr(estimator, "predict")
    assert metadata["model_id"] == model_id
    assert metadata["feature_type"] == spec["feature_type"]
    assert metadata["classifier_type"] == spec["classifier_type"]
    assert metadata["feature_dim"] == expected_dim
    assert metadata["classes"] == list(config.CLASSES)
    assert metadata["training_participants"] == list(config.TRAIN_PARTICIPANTS)
    assert metadata["split_protocol"]["test_used_for_training_or_tuning"] is False
    assert metadata["is_final_model"] is (model_id == config.FINAL_MODEL_ID)

    after = {
        path.name: (path.stat().st_size, path.stat().st_mtime_ns)
        for path in real_models_dir.iterdir()
        if path.is_file()
    }
    assert before == after


@pytest.mark.parametrize("model_id", config.MODEL_IDS)
def test_real_model_dimensions_classes_and_finite_outputs(real_models_dir, model_id):
    joblib_path, metadata_path = config.model_paths(model_id, real_models_dir)
    estimator, metadata = train.load_model_with_metadata(joblib_path, metadata_path)
    spec = config.MODEL_SPECS[model_id]
    feature_type = str(spec["feature_type"])
    expected_dim = (
        config.PIXEL_FEATURE_DIM if feature_type == "pixels" else config.HOG_FEATURE_DIM
    )

    assert estimator.n_features_in_ == expected_dim
    assert [int(label) for label in estimator.classes_] == list(range(len(config.CLASSES)))
    assert metadata["classes"] == list(config.CLASSES)

    for label in range(len(config.CLASSES)):
        silhouette = synthetic_silhouette(label, variant=0, participant_index=2)
        vector = features.extract_feature_vector(silhouette, feature_type)
        assert vector.shape == (expected_dim,)
        assert np.all(np.isfinite(vector))

        first_prediction = train.predict_gesture(estimator, metadata, silhouette)
        second_prediction = train.predict_gesture(estimator, metadata, silhouette)
        assert first_prediction in config.CLASSES
        assert second_prediction == first_prediction

        row = vector.reshape(1, -1)
        raw_prediction = estimator.predict(row)
        assert len(raw_prediction) == 1
        if hasattr(estimator, "decision_function"):
            scores = np.asarray(estimator.decision_function(row))
            assert np.all(np.isfinite(scores))
        if hasattr(estimator, "predict_proba"):
            probabilities = np.asarray(estimator.predict_proba(row))
            assert probabilities.shape[1] == len(config.CLASSES)
            assert np.all(np.isfinite(probabilities))
            assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_final_model_is_identical_copy_of_m4(real_models_dir):
    m4_joblib, m4_metadata = config.model_paths(config.FINAL_MODEL_ID, real_models_dir)
    final_joblib, final_metadata_path = config.final_model_paths(real_models_dir)

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    assert digest(final_joblib) == digest(m4_joblib)
    final_metadata = json.loads(final_metadata_path.read_text(encoding="utf-8"))
    assert final_metadata == json.loads(m4_metadata.read_text(encoding="utf-8"))
    assert final_metadata["is_final_model"] is True

    m4_estimator, m4_payload = train.load_model_with_metadata(m4_joblib, m4_metadata)
    final_estimator, final_payload = train.load_model_with_metadata(final_joblib, final_metadata_path)
    silhouette = synthetic_silhouette(3, variant=0, participant_index=2)
    assert train.predict_gesture(final_estimator, final_payload, silhouette) == train.predict_gesture(
        m4_estimator, m4_payload, silhouette
    )
