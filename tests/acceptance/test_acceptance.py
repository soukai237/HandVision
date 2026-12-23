"""Test d'acceptation de bout en bout sur un mini-dataset synthétique temporaire.

Le parcours reproduit le workflow réel sans toucher aux artefacts de production :
données synthétiques dans ``tmp_path`` -> entraînement CLI -> évaluation CLI ->
reconnaissance temps réel avec le modèle final et déclenchement des commandes.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import synthetic_silhouette, write_synthetic_dataset

import app
import config
import evaluate
import train

pytestmark = pytest.mark.acceptance


def test_full_pipeline_from_synthetic_dataset_to_realtime_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset_dir = write_synthetic_dataset(tmp_path / "dataset", samples_per_class=2)
    features_dir = tmp_path / "features"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"

    # 1) Entraînement CLI réel (M1..M4 + final_model) sans suivi externe configuré.
    train_status = train.main(
        [
            "--dataset",
            str(dataset_dir),
            "--features-dir",
            str(features_dir),
            "--models-dir",
            str(models_dir),
        ]
    )
    assert train_status == 0

    expected_model_files = {
        path.name for model_id in config.MODEL_IDS for path in config.model_paths(model_id, models_dir)
    } | {path.name for path in config.final_model_paths(models_dir)}
    assert len(expected_model_files) == 10
    assert {path.name for path in models_dir.iterdir()} == expected_model_files
    expected_feature_files = {
        "X_pixels.npy",
        "X_hog.npy",
        "y.npy",
        "participants.npy",
        "image_paths.npy",
        "feature_metadata.json",
    }
    assert {path.name for path in features_dir.iterdir()} == expected_feature_files

    # 2) Évaluation CLI réelle sur le participant de test réservé.
    evaluation_status = evaluate.main(
        [
            "--models-dir",
            str(models_dir),
            "--dataset",
            str(dataset_dir),
            "--output-dir",
            str(results_dir),
        ]
    )
    assert evaluation_status == 0

    metrics_path = results_dir / "metrics" / "evaluation_metrics.json"
    assert metrics_path.is_file()
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["protocol"]["train_participants"] == list(config.TRAIN_PARTICIPANTS)
    assert payload["protocol"]["test_participants"] == list(config.TEST_PARTICIPANTS)
    assert payload["protocol"]["test_samples"] == 10
    assert payload["protocol"]["test_used_for_training_or_tuning"] is False
    assert set(payload["models"]) == set(config.MODEL_IDS)
    for model_id in config.MODEL_IDS:
        entry = payload["models"][model_id]
        assert entry["model_id"] == model_id
        assert entry["test_samples"] == 10
        assert 0.0 <= entry["accuracy"] <= 1.0
        assert 0.0 <= entry["macro_f1"] <= 1.0
        assert entry["mean_inference_time_ms"] >= 0.0
        matrix = np.asarray(entry["confusion_matrix"], dtype=np.float64)
        assert matrix.shape == (len(config.CLASSES), len(config.CLASSES))
        assert np.all(np.isfinite(matrix)) and matrix.sum() == 10

    all_result_files = [path for path in results_dir.rglob("*") if path.is_file()]
    assert len(all_result_files) == 30
    assert len([path for path in (results_dir / "metrics").iterdir() if path.is_file()]) == 16
    assert len([path for path in (results_dir / "confusion_matrices").iterdir() if path.is_file()]) == 8
    assert len([path for path in (results_dir / "figures").iterdir() if path.is_file()]) == 6
    assert (results_dir / "metrics" / "evaluation_summary.md").is_file()

    # 3) Reconnaissance temps réel avec le modèle final réellement entraîné.
    final_joblib, final_metadata = config.final_model_paths(models_dir)
    estimator, metadata = train.load_model_with_metadata(final_joblib, final_metadata)
    assert metadata["model_id"] == config.FINAL_MODEL_ID
    silhouette = synthetic_silhouette(3, variant=0, participant_index=2)
    predicted = train.predict_gesture(estimator, metadata, silhouette)
    assert predicted in config.CLASSES

    recognizer = app.RealtimeRecognizer(estimator, metadata)
    for _ in range(4):
        outcome = recognizer.process(silhouette, preprocessing_time_ms=1.0)
        assert outcome.hand_detected is True
        assert outcome.raw_gesture == predicted
        assert outcome.confirmed_gesture is None
        assert outcome.command_event is None
    confirmed = recognizer.process(silhouette, preprocessing_time_ms=1.0)
    assert confirmed.confirmed_gesture == predicted
    assert confirmed.command_event is not None
    assert confirmed.command_event.gesture == predicted
    assert confirmed.command_event.command == config.GESTURE_COMMANDS[predicted]

    repeated = recognizer.process(silhouette)
    assert repeated.confirmed_gesture == predicted
    assert repeated.command_event is None

    lost = recognizer.process(None)
    assert lost.hand_detected is False
    assert lost.stabilizer_count == 0
    assert recognizer.commander.active_gesture is None
    for _ in range(4):
        assert recognizer.process(silhouette).command_event is None
    re_triggered = recognizer.process(silhouette)
    assert re_triggered.confirmed_gesture == predicted
    assert re_triggered.command_event is not None
    assert re_triggered.command_event.command == config.GESTURE_COMMANDS[predicted]
    assert recognizer.commander.total_triggers == 2

    # 4) Aucun artefact de suivi externe n'est créé sans clé ni configuration.
    assert not any(path.name.startswith((".comet", ".opik")) for path in tmp_path.iterdir())
