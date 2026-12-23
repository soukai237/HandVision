"""Tests unitaires de config.py (chemins, classes, commandes, dimensions)."""

from __future__ import annotations

from pathlib import Path

import pytest

import config

pytestmark = pytest.mark.unit


def test_project_paths_are_relative_to_the_repository_root():
    project_root = Path(__file__).resolve().parents[2]
    assert project_root == config.BASE_DIR
    assert project_root / "dataset" == config.DATASET_DIR
    assert project_root / "models" == config.MODELS_DIR
    assert project_root / "results" == config.RESULTS_DIR
    assert config.FEATURES_DIR == config.RESULTS_DIR / "features"
    assert project_root / "screenshots" == config.SCREENSHOTS_DIR
    assert project_root / "reports" == config.REPORTS_DIR


def test_classes_and_gesture_commands_are_consistent():
    assert config.CLASSES == ("fist", "one_finger", "two_fingers", "open_hand", "thumbs_up")
    assert list(config.CLASS_TO_INDEX) == list(config.CLASSES)
    assert {name: index for index, name in enumerate(config.CLASSES)} == config.CLASS_TO_INDEX
    assert config.GESTURE_COMMANDS == {
        "fist": "Pause",
        "one_finger": "Sélectionner",
        "two_fingers": "Suivant",
        "open_hand": "Lecture",
        "thumbs_up": "Valider",
    }
    assert set(config.GESTURE_COMMANDS) == set(config.CLASSES)


def test_participant_protocol_is_strict_and_matches_expected_total():
    assert config.PARTICIPANTS == ("participant_01", "participant_02", "participant_03")
    assert config.TRAIN_PARTICIPANTS == ("participant_01", "participant_02")
    assert config.TEST_PARTICIPANTS == ("participant_03",)
    assert not set(config.TRAIN_PARTICIPANTS) & set(config.TEST_PARTICIPANTS)
    assert config.EXPECTED_TOTAL_IMAGES == 750
    assert config.TARGET_IMAGES_PER_GESTURE == 50


def test_model_paths_helpers_and_final_model_contract(tmp_path):
    assert config.MODEL_IDS == ("M1", "M2", "M3", "M4")
    assert config.FINAL_MODEL_ID == "M4"
    assert config.model_file_stem("M4") == "M4_hog_svm"
    joblib_path, metadata_path = config.model_paths("M4", tmp_path)
    assert joblib_path == tmp_path / "M4_hog_svm.joblib"
    assert metadata_path == tmp_path / "M4_hog_svm.json"
    final_joblib, final_metadata = config.final_model_paths(tmp_path)
    assert final_joblib == tmp_path / "final_model.joblib"
    assert final_metadata == tmp_path / "final_model.json"
    with pytest.raises(ValueError, match="inconnu"):
        config.model_file_stem("M9")


def test_image_roi_and_feature_dimensions_are_consistent():
    x, y, width, height = config.ROI
    assert x >= 0 and y >= 0
    assert x + width <= config.FRAME_WIDTH
    assert y + height <= config.FRAME_HEIGHT
    assert config.IMAGE_SIZE == 64
    assert config.PIXEL_FEATURE_DIM == config.IMAGE_SIZE * config.IMAGE_SIZE == 4096
    assert config.HOG_FEATURE_DIM == 1764
    assert config.HOG_ORIENTATIONS == 9
    assert config.HOG_PIXELS_PER_CELL == (8, 8)
    assert config.HOG_CELLS_PER_BLOCK == (2, 2)
    assert config.HOG_BLOCK_NORM == "L2-Hys"
    assert config.KNN_PARAMS == {"n_neighbors": 5}
    assert config.SVM_PARAMS == {"kernel": "rbf", "C": 10.0, "gamma": "scale"}
    assert config.STABILIZATION_WINDOW == 5
    assert config.STABILIZATION_MIN_VOTES == 3
