"""Tests unitaires de train.py (séparation stricte, modèles, métadonnées, cache)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import synthetic_silhouette, write_synthetic_dataset
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import config
import features as ft
import train


@pytest.fixture(scope="module")
def trained_workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("train_workspace")
    dataset = write_synthetic_dataset(root / "dataset", samples_per_class=2)
    bundle = ft.build_feature_matrices(dataset)
    models_dir = root / "models"
    results = train.train_all_models(bundle, models_dir)
    return {"root": root, "dataset": dataset, "bundle": bundle, "models_dir": models_dir, "results": results}


def _predict_all_models(models_dir: Path, bundle: ft.FeatureBundle) -> dict[str, np.ndarray]:
    test_mask = bundle.participants == config.TEST_PARTICIPANTS[0]
    predictions: dict[str, np.ndarray] = {}
    for model_id in config.MODEL_IDS:
        model_path, metadata_path = config.model_paths(model_id, models_dir)
        estimator, metadata = train.load_model_with_metadata(model_path, metadata_path)
        features = bundle.X_pixels if metadata["feature_type"] == "pixels" else bundle.X_hog
        predictions[model_id] = estimator.predict(features[test_mask])
    return predictions


# ---------------------------------------------------------------------------
# Séparation stricte par participant
# ---------------------------------------------------------------------------
def test_split_by_participant_uses_only_01_02_for_train_and_03_for_test():
    participants = np.array(
        [
            "participant_03",
            "participant_01",
            "participant_02",
            "participant_03",
            "participant_01",
            "participant_02",
        ]
    )
    labels = np.array([0, 1, 2, 3, 4, 0])

    train_indices, test_indices = train.split_by_participant(participants, labels)

    assert train_indices.tolist() == [1, 2, 4, 5]
    assert test_indices.tolist() == [0, 3]
    assert set(participants[train_indices].tolist()) == {"participant_01", "participant_02"}
    assert set(participants[test_indices].tolist()) == {"participant_03"}
    assert not (set(train_indices.tolist()) & set(test_indices.tolist()))
    assert train_indices.dtype == np.intp and test_indices.dtype == np.intp


def test_split_by_participant_rejects_unknown_overlap_and_misaligned_data():
    y = np.zeros(3, dtype=int)
    with pytest.raises(train.TrainingError, match="hors protocole"):
        train.split_by_participant(np.array(["participant_01", "participant_03", "participant_04"]), y)
    with pytest.raises(train.TrainingError, match="Fuite"):
        train.split_by_participant(
            np.array(["participant_01", "participant_03", "participant_02"]),
            y,
            train_participants=("participant_01", "participant_02"),
            test_participants=("participant_02", "participant_03"),
        )
    with pytest.raises(train.TrainingError):
        train.split_by_participant(np.array(["participant_01", "participant_02"]), np.zeros(2))
    with pytest.raises(train.TrainingError):
        train.split_by_participant(np.array(["participant_01", "participant_03"]), np.zeros(1))
    with pytest.raises(train.TrainingError):
        train.split_by_participant(np.array(["participant_03"]), np.zeros(1))
    with pytest.raises(train.TrainingError):
        train.split_by_participant(np.array(["participant_01", "participant_03"]), np.zeros(2), train_participants=())


# ---------------------------------------------------------------------------
# Construction et entraînement d'un modèle
# ---------------------------------------------------------------------------
def test_model_specs_match_required_fixed_parameters():
    assert config.MODEL_IDS == ("M1", "M2", "M3", "M4")
    assert config.FINAL_MODEL_ID == "M4"
    expected = {
        "M1": ("pixels", "knn"),
        "M2": ("pixels", "svm"),
        "M3": ("hog", "knn"),
        "M4": ("hog", "svm"),
    }
    for model_id, (feature_type, classifier_type) in expected.items():
        spec = config.MODEL_SPECS[model_id]
        assert spec["feature_type"] == feature_type
        assert spec["classifier_type"] == classifier_type

    m1 = train.build_classifier("M1")
    m2 = train.build_classifier("M2")
    m3 = train.build_classifier("M3")
    m4 = train.build_classifier("M4")
    assert isinstance(m1, KNeighborsClassifier) and m1.n_neighbors == 5
    assert isinstance(m3, KNeighborsClassifier) and m3.n_neighbors == 5
    for svm in (m2, m4):
        assert isinstance(svm, SVC)
        assert svm.kernel == "rbf" and svm.C == 10.0 and svm.gamma == "scale"
    with pytest.raises(train.TrainingError):
        train.build_classifier("M5")


def test_train_model_accepts_valid_tiny_set_and_rejects_invalid_inputs():
    rng = np.random.default_rng(42)
    # 3 échantillons bien séparés par classe : le k-NN (k=5) retrouve chaque classe.
    x_train = np.zeros((15, config.PIXEL_FEATURE_DIM))
    y_train = np.repeat(np.arange(5, dtype=np.int64), 3)
    for class_index in range(5):
        rows = slice(class_index * 3, class_index * 3 + 3)
        x_train[rows, class_index * 10] = 1.0 + rng.random(3) * 0.01
    fitted = train.train_model("M1", x_train, y_train)
    assert isinstance(fitted, KNeighborsClassifier)
    assert fitted.predict(x_train).tolist() == y_train.tolist()

    with pytest.raises(train.TrainingError):
        train.train_model("M1", x_train[:, :100], y_train)
    with pytest.raises(train.TrainingError):
        train.train_model("M1", x_train[:12], y_train[:12])  # classe manquante
    bad = x_train.copy()
    bad[0, 0] = np.nan
    with pytest.raises(train.TrainingError, match="non finies"):
        train.train_model("M1", bad, y_train)
    with pytest.raises(train.TrainingError):
        train.train_model("M1", x_train, y_train[:4])
    with pytest.raises(train.TrainingError):
        train.train_model("M9", x_train, y_train)


# ---------------------------------------------------------------------------
# Entraînement des quatre modèles et sauvegarde
# ---------------------------------------------------------------------------
def test_train_all_models_saves_all_models_final_model_and_metadata(trained_workspace):
    models_dir = trained_workspace["models_dir"]
    results = trained_workspace["results"]
    bundle = trained_workspace["bundle"]

    assert list(results) == ["M1", "M2", "M3", "M4"]
    expected_files = {
        "M1_pixels_knn.joblib",
        "M1_pixels_knn.json",
        "M2_pixels_svm.joblib",
        "M2_pixels_svm.json",
        "M3_hog_knn.joblib",
        "M3_hog_knn.json",
        "M4_hog_svm.joblib",
        "M4_hog_svm.json",
        "final_model.joblib",
        "final_model.json",
    }
    assert {path.name for path in models_dir.iterdir()} == expected_files

    for model_id in config.MODEL_IDS:
        model_path, metadata_path = config.model_paths(model_id, models_dir)
        estimator, metadata = train.load_model_with_metadata(model_path, metadata_path)
        spec = config.MODEL_SPECS[model_id]
        assert metadata["model_id"] == model_id
        assert metadata["name"] == spec["name"]
        assert metadata["feature_type"] == spec["feature_type"]
        assert metadata["classifier_type"] == spec["classifier_type"]
        assert metadata["feature_dim"] == (4096 if spec["feature_type"] == "pixels" else 1764)
        assert metadata["classes"] == list(config.CLASSES)
        assert metadata["training_participants"] == ["participant_01", "participant_02"]
        assert metadata["is_final_model"] is (model_id == "M4")
        assert datetime.fromisoformat(metadata["training_date"]).tzinfo is not None
        assert metadata["dataset_info"]["total_samples"] == 30
        assert metadata["dataset_info"]["training_samples"] == 20
        assert metadata["dataset_info"]["reserved_test_samples"] == 10
        assert metadata["dataset_info"]["participants"] == list(config.PARTICIPANTS)
        assert metadata["dataset_info"]["training_class_counts"] == {name: 4 for name in config.CLASSES}
        assert metadata["dataset_info"]["total_class_counts"] == {name: 6 for name in config.CLASSES}
        assert metadata["dataset_fingerprint"] == bundle.dataset_fingerprint
        assert metadata["split_protocol"]["test_used_for_training_or_tuning"] is False
        assert metadata["split_protocol"]["final_model_fixed_in_advance"] == "M4"
        assert metadata["split_protocol"]["test_participants_reserved"] == ["participant_03"]
        assert "participant_03" not in metadata["training_participants"]
        assert metadata["classifier_params"]
        assert hasattr(estimator, "predict")

    m1_meta = results["M1"]["metadata"]
    assert m1_meta["feature_params"] == {"normalization": "pixel / 255.0", "image_size": 64}
    assert m1_meta["classifier_params"] == {"n_neighbors": 5}
    m4_meta = results["M4"]["metadata"]
    assert m4_meta["feature_params"] == {
        "orientations": 9,
        "pixels_per_cell": [8, 8],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys",
    }
    assert m4_meta["classifier_params"] == {"kernel": "rbf", "C": 10.0, "gamma": "scale"}


def test_final_model_is_m4_copy_with_matching_metadata(trained_workspace):
    models_dir = trained_workspace["models_dir"]
    m4_model_path, m4_metadata_path = config.model_paths("M4", models_dir)
    final_model_path, final_metadata_path = config.final_model_paths(models_dir)

    assert final_model_path.read_bytes() == m4_model_path.read_bytes()
    final_metadata = json.loads(final_metadata_path.read_text(encoding="utf-8"))
    m4_metadata = json.loads(m4_metadata_path.read_text(encoding="utf-8"))
    assert final_metadata == m4_metadata
    assert final_metadata["model_id"] == config.FINAL_MODEL_ID == "M4"
    assert final_metadata["is_final_model"] is True
    assert final_metadata["feature_type"] == "hog"
    assert final_metadata["classifier_type"] == "svm"

    loaded_model, loaded_metadata = train.load_model_with_metadata(final_model_path)
    assert loaded_metadata["model_id"] == "M4"
    silhouette = synthetic_silhouette(2, variant=0, participant_index=2)
    prediction = train.predict_gesture(loaded_model, loaded_metadata, silhouette)
    assert prediction in config.CLASSES
    with pytest.raises(ft.FeatureError):
        train.predict_gesture(loaded_model, loaded_metadata, np.zeros((32, 32), dtype=np.uint8))


def test_training_is_strictly_independent_of_test_participant_labels(trained_workspace, tmp_path):
    bundle = trained_workspace["bundle"]
    baseline_dir = tmp_path / "models_baseline"
    shutil.copytree(trained_workspace["models_dir"], baseline_dir)

    # On modifie uniquement les labels des échantillons du participant de test
    # (permutation cyclique qui conserve les 5 classes dans le test).
    y_permuted = bundle.y.copy()
    test_mask = bundle.participants == "participant_03"
    y_permuted[test_mask] = (y_permuted[test_mask] + 1) % len(config.CLASSES)
    permuted_bundle = ft.FeatureBundle(
        X_pixels=bundle.X_pixels.copy(),
        X_hog=bundle.X_hog.copy(),
        y=y_permuted,
        participants=bundle.participants.copy(),
        image_paths=bundle.image_paths.copy(),
        dataset_fingerprint=bundle.dataset_fingerprint + "_permuted_test_labels",
    )
    permuted_dir = tmp_path / "models_permuted"
    train.train_all_models(permuted_bundle, permuted_dir)

    baseline_predictions = _predict_all_models(baseline_dir, bundle)
    permuted_predictions = _predict_all_models(permuted_dir, bundle)
    for model_id in config.MODEL_IDS:
        assert np.array_equal(baseline_predictions[model_id], permuted_predictions[model_id])
    # Vérification directe que les modèles n'ont vu que 20 échantillons d'entraînement
    m1, _ = train.load_model_with_metadata(*config.model_paths("M1", permuted_dir))
    assert m1._fit_X.shape[0] == 20
    m4, _ = train.load_model_with_metadata(*config.model_paths("M4", permuted_dir))
    assert int(np.sum(m4.n_support_)) <= 20


# ---------------------------------------------------------------------------
# Chargement, erreurs et cache de caractéristiques
# ---------------------------------------------------------------------------
def test_load_model_with_metadata_reports_clear_errors(trained_workspace, tmp_path):
    models_dir = trained_workspace["models_dir"]
    with pytest.raises(train.TrainingError, match="introuvable"):
        train.load_model_with_metadata(tmp_path / "absent.joblib")

    copied = tmp_path / "models_copy"
    shutil.copytree(models_dir, copied)
    m4_model, m4_metadata = config.model_paths("M4", copied)

    metadata = json.loads(m4_metadata.read_text(encoding="utf-8"))
    metadata_bad_classes = dict(metadata, classes=["fist"])
    m4_metadata.write_text(json.dumps(metadata_bad_classes), encoding="utf-8")
    with pytest.raises(train.TrainingError, match="Classes"):
        train.load_model_with_metadata(m4_model, m4_metadata)

    metadata_bad_dim = dict(metadata, feature_dim=123)
    m4_metadata.write_text(json.dumps(metadata_bad_dim), encoding="utf-8")
    with pytest.raises(train.TrainingError, match="Dimension"):
        train.load_model_with_metadata(m4_model, m4_metadata)

    m4_metadata.write_text("{json invalide", encoding="utf-8")
    with pytest.raises(train.TrainingError, match="illisibles"):
        train.load_model_with_metadata(m4_model, m4_metadata)

    m4_metadata.unlink()
    with pytest.raises(train.TrainingError, match="introuvables"):
        train.load_model_with_metadata(m4_model, m4_metadata)

    broken_model = tmp_path / "broken.joblib"
    broken_model.write_bytes(b"fichier joblib invalide")
    valid_metadata = config.model_paths("M4", models_dir)[1]
    with pytest.raises(train.TrainingError, match="Chargement"):
        train.load_model_with_metadata(broken_model, valid_metadata)


def test_load_or_build_feature_bundle_uses_verified_cache(synthetic_dataset, tmp_path):
    features_dir = tmp_path / "features"
    first_bundle, first_origin = train.load_or_build_feature_bundle(synthetic_dataset, features_dir)
    assert first_origin == "reconstruit"
    assert (features_dir / "feature_metadata.json").is_file()
    assert first_bundle.X_hog.shape == (30, 1764)

    second_bundle, second_origin = train.load_or_build_feature_bundle(synthetic_dataset, features_dir)
    assert second_origin == "cache"
    assert np.array_equal(second_bundle.X_pixels, first_bundle.X_pixels)
    assert second_bundle.dataset_fingerprint == first_bundle.dataset_fingerprint

    # Le dataset change -> le cache doit être reconstruit (empreinte différente).
    changed_file = synthetic_dataset / "participant_02" / "open_hand" / "s01_0001.png"
    cv2.imwrite(str(changed_file), synthetic_silhouette(3, variant=4, participant_index=1))
    third_bundle, third_origin = train.load_or_build_feature_bundle(synthetic_dataset, features_dir)
    assert third_origin == "reconstruit"
    assert third_bundle.dataset_fingerprint != first_bundle.dataset_fingerprint

    _, forced_origin = train.load_or_build_feature_bundle(synthetic_dataset, features_dir, rebuild=True)
    assert forced_origin == "reconstruit"


def test_train_main_cli_success_and_error(synthetic_dataset, tmp_path, capsys):
    models_dir = tmp_path / "models"
    features_dir = tmp_path / "features"
    arguments = [
        "--dataset",
        str(synthetic_dataset),
        "--features-dir",
        str(features_dir),
        "--models-dir",
        str(models_dir),
    ]
    assert train.main(arguments) == 0
    captured = capsys.readouterr()
    assert "M1" in captured.out and "M4" in captured.out
    assert "final_model.joblib" in captured.out
    assert "participant_03" in captured.out
    assert (models_dir / "final_model.joblib").is_file()
    assert (models_dir / "final_model.json").is_file()

    assert train.main(arguments) == 0
    assert "Caractéristiques : cache" in capsys.readouterr().out

    assert train.main(["--dataset", str(tmp_path / "absent"), "--models-dir", str(models_dir)]) == 1
    assert "Erreur" in capsys.readouterr().err


pytestmark = pytest.mark.integration
