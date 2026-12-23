"""Tests unitaires de Comet ML : modes, journalisation et robustesse."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import config
from tracking.comet_tracker import CometTracker, log_evaluation_run, log_training_run
from tracking.config import CometSettings, get_comet_settings

pytestmark = pytest.mark.unit


def _offline_settings(monkeypatch, tmp_path: Path) -> CometSettings:
    monkeypatch.setenv("COMET_OFFLINE", "true")
    monkeypatch.setenv("COMET_OFFLINE_DIRECTORY", str(tmp_path / "comet-runs"))
    monkeypatch.setenv("COMET_PROJECT_NAME", "hand-gesture-recognition-test")
    return get_comet_settings()


def _training_results(models_dir: Path) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    for index, model_id in enumerate(config.MODEL_IDS):
        joblib_path, metadata_path = config.model_paths(model_id, models_dir)
        metadata = {
            "model_id": model_id,
            "name": config.MODEL_SPECS[model_id]["name"],
            "feature_type": config.MODEL_SPECS[model_id]["feature_type"],
            "dataset_info": {"total_samples": 30, "training_samples": 20},
            "dataset_fingerprint": "empreinte-test",
        }
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        results[model_id] = {
            "model_path": joblib_path,
            "metadata_path": metadata_path,
            "metadata": metadata,
            "training_time_s": 0.125 * (index + 1),
        }
    final_joblib, final_metadata = config.final_model_paths(models_dir)
    final_joblib.write_bytes(b"modele-final-test")
    final_metadata.write_text(json.dumps({"model_id": config.FINAL_MODEL_ID, "is_final_model": True}), encoding="utf-8")
    return results


def _evaluation_results() -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    for index, model_id in enumerate(config.MODEL_IDS):
        results[model_id] = {
            "model_id": model_id,
            "accuracy": 0.80 + index * 0.01,
            "macro_precision": 0.79 + index * 0.01,
            "macro_recall": 0.78 + index * 0.01,
            "macro_f1": 0.77 + index * 0.01,
            "mean_inference_time_ms": 2.5 + index * 0.2,
            "total_inference_time_s": 0.025 + index * 0.002,
            "test_samples": 10,
        }
    return results


def test_tracker_without_key_is_disabled_and_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    tracker = CometTracker(get_comet_settings(env={}))
    assert tracker.settings.mode == "disabled"
    assert tracker.start() is False
    assert tracker.active is False
    assert tracker.log_parameters({"a": 1}) is False
    assert tracker.log_metrics({"m": 1}) is False
    assert tracker.log_asset(tmp_path / "absent.json") is False
    assert tracker.add_tag("test") is False
    tracker.end()
    assert list(tmp_path.iterdir()) == []


def test_offline_mode_uses_local_directory_and_logs_safely(fake_comet, monkeypatch, tmp_path, capsys):
    settings = _offline_settings(monkeypatch, tmp_path)
    tracker = CometTracker(settings)
    assert tracker.start(name="offline-run", tags=["training"]) is True
    assert tracker.active is True

    assert len(fake_comet.experiments) == 1
    experiment = fake_comet.experiments[0]
    start_call = fake_comet.start_calls[0]
    assert start_call["online"] is False
    assert "api_key" not in start_call
    assert start_call["project_name"] == "hand-gesture-recognition-test"
    config_kwargs = fake_comet.configs[0]
    assert config_kwargs["offline_directory"] == str(tmp_path / "comet-runs")
    assert config_kwargs["disabled"] is False
    assert config_kwargs["name"] == "offline-run"
    assert config_kwargs["tags"] == ["training"]
    for key in (
        "log_code",
        "log_graph",
        "parse_args",
        "log_git_metadata",
        "log_git_patch",
        "log_env_details",
        "log_env_cpu",
        "log_env_gpu",
        "log_env_host",
        "log_env_network",
        "log_env_disk",
        "auto_param_logging",
        "auto_metric_logging",
        "auto_log_co2",
    ):
        assert config_kwargs[key] is False

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    assert tracker.log_parameters({"n_neighbors": 5, "image": image}) is True
    logged_parameters, _ = experiment.parameters[0]
    assert logged_parameters["n_neighbors"] == 5
    assert logged_parameters["image"] == {"type": "ndarray", "shape": [4, 4, 3], "dtype": "uint8"}

    assert tracker.log_metrics({"accuracy": 0.86}, prefix="M4", step=3) is True
    assert experiment.metrics[0] == ({"accuracy": 0.86}, {"prefix": "M4", "step": 3})

    artifact = tmp_path / "summary.json"
    artifact.write_text('{"ok": true}', encoding="utf-8")
    assert tracker.log_asset(artifact, file_name="summary.json", metadata={"kind": "metrics"}) is True
    assert experiment.assets == [(str(artifact), {"file_name": "summary.json", "metadata": {"kind": "metrics"}})]
    assert tracker.log_asset(tmp_path / "absent.json") is False
    assert len(experiment.assets) == 1

    assert tracker.add_tag("final") is True
    assert experiment.tags == ["final"]
    tracker.end()
    assert tracker.active is False
    assert experiment.ended is True
    assert tracker.error is None


def test_online_mode_passes_api_key_and_workspace(fake_comet, monkeypatch):
    monkeypatch.setenv("COMET_API_KEY", "cle-secrete-test")
    monkeypatch.setenv("COMET_WORKSPACE", "espace-test")
    monkeypatch.setenv("COMET_PROJECT_NAME", "projet-test")
    monkeypatch.setenv("COMET_OFFLINE", "false")
    tracker = CometTracker(get_comet_settings())
    assert tracker.settings.mode == "online"
    assert tracker.start() is True
    call = fake_comet.start_calls[0]
    assert call["online"] is True
    assert call["api_key"] == "cle-secrete-test"
    assert call["workspace"] == "espace-test"
    assert call["project_name"] == "projet-test"
    tracker.end()
    assert fake_comet.experiments[0].ended is True


def test_start_failure_is_absorbed_without_leaking_secret_or_retrying(fake_comet, monkeypatch):
    monkeypatch.setenv("COMET_API_KEY", "cle-tres-secrete")
    monkeypatch.setenv("COMET_OFFLINE", "false")
    fake_comet.state["fail_start"] = True
    tracker = CometTracker(get_comet_settings())
    assert tracker.start() is False
    assert tracker.active is False
    assert tracker.error is not None and "ConnectionError" in tracker.error
    assert "cle-tres-secrete" not in tracker.error
    assert len(fake_comet.start_calls) == 1

    fake_comet.state["fail_start"] = False
    assert tracker.start() is False  # pas de nouvelle tentative après échec
    assert len(fake_comet.start_calls) == 1


def test_logging_and_end_errors_are_absorbed(fake_comet, monkeypatch, tmp_path):
    settings = _offline_settings(monkeypatch, tmp_path)
    tracker = CometTracker(settings)
    assert tracker.start() is True
    artifact = tmp_path / "artifact.json"
    artifact.write_text("{}", encoding="utf-8")

    fake_comet.state["fail_log_parameters"] = True
    fake_comet.state["fail_log_metrics"] = True
    fake_comet.state["fail_log_asset"] = True
    fake_comet.state["fail_add_tag"] = True
    fake_comet.state["fail_end"] = True

    assert tracker.log_parameters({"a": 1}) is False
    assert tracker.log_metrics({"m": 1.0}) is False
    assert tracker.log_asset(artifact) is False
    assert tracker.add_tag("x") is False
    assert tracker.active is True
    assert tracker.error is not None and "RuntimeError" in tracker.error
    tracker.end()
    assert tracker.active is False
    assert tracker.error is not None and "end indisponible" in tracker.error


def test_training_and_evaluation_hooks_do_nothing_when_disabled(fake_comet, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert log_training_run({}, feature_origin="cache", models_dir=tmp_path / "models") is False
    artifacts = SimpleNamespace(results={}, output_dir=tmp_path, written_files=[])
    assert log_evaluation_run(artifacts) is False
    assert fake_comet.start_calls == []
    assert list(tmp_path.iterdir()) == []


def test_log_training_run_offline_logs_parameters_metrics_environment_and_artifacts(fake_comet, monkeypatch, tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    results = _training_results(models_dir)
    _offline_settings(monkeypatch, tmp_path)

    assert log_training_run(results, feature_origin="cache", models_dir=models_dir) is True
    assert len(fake_comet.experiments) == 1
    experiment = fake_comet.experiments[0]
    assert fake_comet.start_calls[0]["online"] is False
    assert fake_comet.configs[0]["tags"] == ["training", config.FINAL_MODEL_ID]
    assert fake_comet.configs[0]["name"].startswith("train-")

    parameters: dict[str, object] = {}
    for payload, kwargs in experiment.parameters:
        assert kwargs == {}
        parameters.update(payload)
    assert parameters["run"]["command"] == "train"
    assert parameters["run"]["feature_origin"] == "cache"
    assert parameters["dataset"]["total_samples"] == 30
    assert parameters["dataset"]["training_samples"] == 20
    assert parameters["dataset"]["dataset_fingerprint"] == "empreinte-test"
    assert parameters["classifiers"]["knn"] == dict(config.KNN_PARAMS)
    assert parameters["environment"]["packages"]["numpy"]
    assert parameters["models"]["M4"]["feature_type"] == "hog"

    metric_prefixes = []
    for metrics, kwargs in experiment.metrics:
        metric_prefixes.append(kwargs["prefix"])
        assert metrics["training_time_s"] > 0
    assert metric_prefixes == list(config.MODEL_IDS)

    logged_assets = {Path(path).name for path, _ in experiment.assets}
    expected_assets = {config.model_paths(model_id, models_dir)[1].name for model_id in config.MODEL_IDS}
    expected_assets.add("final_model.joblib")
    expected_assets.add("final_model.json")
    assert logged_assets == expected_assets
    assert not any(name.endswith((".png", ".npy", ".npz")) for name in logged_assets)
    assert all(Path(path).is_file() and Path(path).is_relative_to(models_dir) for path, _ in experiment.assets)
    assert experiment.ended is True


def test_log_evaluation_run_offline_logs_metrics_and_only_existing_artifacts(fake_comet, monkeypatch, tmp_path):
    output_dir = tmp_path / "results"
    existing_files = [
        "metrics/evaluation_metrics.json",
        "metrics/model_comparison.md",
        "figures/comparison_metrics.png",
        "confusion_matrices/M1_confusion_matrix.csv",
        "confusion_matrices/confusion_matrix_M4.png",
    ]
    for relative in existing_files:
        target = output_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"artefact-test")
    results = _evaluation_results()
    artifacts = SimpleNamespace(results=results, output_dir=output_dir, written_files=[])
    _offline_settings(monkeypatch, tmp_path)

    assert log_evaluation_run(artifacts) is True
    assert len(fake_comet.experiments) == 1
    experiment = fake_comet.experiments[0]
    assert fake_comet.start_calls[0]["online"] is False
    assert fake_comet.configs[0]["tags"] == ["evaluation", config.FINAL_MODEL_ID]
    assert fake_comet.configs[0]["name"].startswith("evaluate-")

    parameters: dict[str, object] = {}
    for payload, _ in experiment.parameters:
        parameters.update(payload)
    assert parameters["run"]["command"] == "evaluate"
    assert parameters["run"]["test_samples"] == 10
    assert parameters["run"]["models"] == list(config.MODEL_IDS)
    assert parameters["environment"]["python_version"].startswith("3.11")

    assert len(experiment.metrics) == len(config.MODEL_IDS)
    for metrics, kwargs in experiment.metrics:
        model_id = kwargs["prefix"]
        assert model_id in results
        assert metrics["accuracy"] == results[model_id]["accuracy"]
        assert metrics["macro_f1"] == results[model_id]["macro_f1"]
        assert metrics["mean_inference_time_ms"] == results[model_id]["mean_inference_time_ms"]

    logged_names = {kwargs["file_name"] for _, kwargs in experiment.assets}
    assert logged_names == set(existing_files)
    assert all(Path(path).is_relative_to(output_dir) for path, _ in experiment.assets)
    assert experiment.ended is True
