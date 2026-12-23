"""Tests unitaires d'Opik : traçage réel, erreurs absorbées et temps réel non bloquant."""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest
from conftest import make_empty_roi, make_hand_roi, synthetic_silhouette

import app
import config
import evaluate
import features
import preprocessing
import train
from tracking import opik_tracker

pytestmark = pytest.mark.unit


def _active_client(fake_opik):
    assert fake_opik.clients, "le client Opik simulé aurait dû être créé"
    return fake_opik.clients[0]


def _wait_for_async_trace(fake_opik, *, timeout: float = 2.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if fake_opik.clients:
            traces = fake_opik.clients[-1].traces
            if traces and traces[-1].ended:
                return traces[-1]
        time.sleep(0.01)
    raise AssertionError("Le trace Opik asynchrone n'a pas été clôturé à temps.")


def test_opik_without_key_is_inactive_and_uses_noop_handles(monkeypatch):
    monkeypatch.delenv("OPIK_API_KEY", raising=False)
    monkeypatch.setenv("OPIK_DISABLED", "true")
    opik_tracker.reset_tracker()
    tracker = opik_tracker.get_tracker()
    assert tracker.configured is False
    assert tracker.ensure_client() is False
    assert tracker.active is False
    assert opik_tracker.is_enabled() is False
    assert tracker.error is None

    with opik_tracker.track_trace("racine", metadata={"a": 1}) as handle:
        assert isinstance(handle, opik_tracker._NoopHandle)
        handle.update(metadata={"b": 2})
        handle.set_output({"ok": True})
        handle.set_error(ValueError("ignorée"))
    with opik_tracker.track_span("span") as handle:
        assert isinstance(handle, opik_tracker._NoopHandle)
    assert opik_tracker.record_recognition_async({"step": "reconnaissance"}, []) is False
    assert opik_tracker.flush(timeout=1) is False
    assert tracker.active is False


def test_client_initialization_uses_settings_and_reset_shuts_down(fake_opik):
    tracker = opik_tracker.get_tracker()
    assert tracker.configured is True
    assert tracker.ensure_client() is True
    client = _active_client(fake_opik)
    assert client.init_kwargs == {
        "project_name": "hand-gesture-recognition-test",
        "workspace": "workspace-test",
        "api_key": "cle-test-locale",
        "batching": True,
    }
    assert tracker.ensure_client() is True
    assert len(fake_opik.clients) == 1
    assert opik_tracker.get_tracker() is tracker
    assert tracker.active is True

    assert opik_tracker.flush(timeout=5) is True
    assert client.flushed == 1

    opik_tracker.reset_tracker()
    assert client.ended is True
    assert client.end_kwargs == {"timeout": 1, "flush": False}
    assert client.flushed >= 2

    fresh = opik_tracker.get_tracker()
    assert fresh is not tracker
    assert fresh.active is False  # initialisation paresseuse


def test_client_initialization_failure_is_absorbed(fake_opik):
    fake_opik.state["fail_client_init"] = True
    opik_tracker.reset_tracker()
    tracker = opik_tracker.get_tracker()
    assert tracker.ensure_client() is False
    assert tracker.active is False
    assert tracker.error is not None and "ConnectionError" in tracker.error
    assert "cle-test-locale" not in tracker.error
    assert fake_opik.clients == []
    assert tracker.ensure_client() is False
    with opik_tracker.track_trace("racine") as handle:
        assert isinstance(handle, opik_tracker._NoopHandle)
    assert fake_opik.clients == []


def test_cached_tracker_is_rebuilt_when_settings_change(fake_opik, monkeypatch):
    first = opik_tracker.get_tracker()
    assert first.ensure_client() is True
    first_client = _active_client(fake_opik)

    monkeypatch.setenv("OPIK_PROJECT_NAME", "autre-projet")
    second = opik_tracker.get_tracker()
    assert second is not first
    assert first_client.ended is True
    assert second.active is False
    assert second.ensure_client() is True
    second_client = fake_opik.clients[1]
    assert second_client.init_kwargs["project_name"] == "autre-projet"


def test_trace_and_spans_record_timing_metadata_status_and_errors(fake_opik):
    with opik_tracker.track_trace(
        "complete",
        input={"array": np.zeros((2, 2), dtype=np.uint8), "step": "global"},
        metadata={"run": 1},
        tags=["t1"],
    ) as trace_handle:
        trace_handle.update(metadata={"expected": "fist"})
        with opik_tracker.track_span(
            "preprocessing",
            input={"frame": np.zeros((4, 4, 3), dtype=np.uint8)},
            metadata={"step": 1},
        ) as span_handle:
            span_handle.set_output({"hand_detected": True})
        with (
            pytest.raises(ValueError, match="boum"),
            opik_tracker.track_span("prediction", metadata={"model_id": "M4"}) as failing,
        ):
            failing.set_output({"predicted_class": None})
            raise ValueError("boum")
        trace_handle.set_output({"status": "ok"})

    with pytest.raises(RuntimeError, match="échec racine"), opik_tracker.track_trace("failing", metadata={"x": 1}):
        raise RuntimeError("échec racine")

    client = _active_client(fake_opik)
    assert len(client.traces) == 2
    trace = client.traces[0]
    assert trace.name == "complete"
    assert trace.ended is True
    assert trace.create_kwargs["tags"] == ["t1"]
    assert trace.create_kwargs["input"]["array"] == {"type": "ndarray", "shape": [2, 2], "dtype": "uint8"}
    metadata = trace.end_kwargs["metadata"]
    assert metadata["status"] == "ok"
    assert metadata["run"] == 1
    assert metadata["expected"] == "fist"
    assert metadata["duration_ms"] >= 0
    assert trace.end_kwargs["output"] == {"status": "ok"}
    assert "error_info" not in trace.end_kwargs

    assert len(trace.children) == 2
    preprocessing_span, prediction_span = trace.children
    assert preprocessing_span.name == "preprocessing"
    assert preprocessing_span.ended is True
    assert preprocessing_span.end_kwargs["metadata"]["status"] == "ok"
    assert preprocessing_span.end_kwargs["metadata"]["step"] == 1
    assert preprocessing_span.end_kwargs["metadata"]["duration_ms"] >= 0
    assert preprocessing_span.end_kwargs["output"] == {"hand_detected": True}

    assert prediction_span.name == "prediction"
    assert prediction_span.ended is True
    assert prediction_span.end_kwargs["metadata"]["status"] == "error"
    error_info = prediction_span.end_kwargs["error_info"]
    assert error_info["exception_type"] == "ValueError"
    assert "boum" in error_info["message"]
    assert "ValueError" in error_info["traceback"]
    assert prediction_span.end_kwargs["output"] == {"predicted_class": None}

    failing_trace = client.traces[1]
    assert failing_trace.ended is True
    assert failing_trace.end_kwargs["metadata"]["status"] == "error"
    assert failing_trace.end_kwargs["error_info"]["exception_type"] == "RuntimeError"
    assert "échec racine" in failing_trace.end_kwargs["error_info"]["message"]


def test_real_vision_operations_are_traced_without_raw_images(fake_opik):
    background = preprocessing.calibrate_background(make_empty_roi())
    result = preprocessing.process_roi(make_hand_roi("open_hand"), background)
    assert result.hand_detected is True and result.silhouette is not None
    vector = features.extract_feature_vector(result.silhouette, "hog")
    assert vector.shape == (config.HOG_FEATURE_DIM,)

    class FakePixelsEstimator:
        def predict(self, matrix: np.ndarray) -> np.ndarray:
            assert matrix.shape == (1, config.PIXEL_FEATURE_DIM)
            assert np.all(np.isfinite(matrix))
            return np.array([0], dtype=np.int64)

    metadata = {
        "model_id": "M1",
        "name": "Pixels bruts + k-NN",
        "feature_type": "pixels",
        "feature_dim": config.PIXEL_FEATURE_DIM,
        "classifier_type": "knn",
        "classes": list(config.CLASSES),
    }
    prediction = train.predict_gesture(
        FakePixelsEstimator(), metadata, synthetic_silhouette(4), expected_class="thumbs_up"
    )
    assert prediction == "fist"  # expected_class ne modifie jamais la prédiction

    client = _active_client(fake_opik)
    assert [trace.name for trace in client.traces] == [
        "preprocessing.process_roi",
        "features.extract_feature_vector",
        "prediction",
    ]

    preprocessing_trace = client.traces[0]
    assert preprocessing_trace.ended is True
    pre_metadata = preprocessing_trace.end_kwargs["metadata"]
    assert pre_metadata["status"] == "ok"
    assert pre_metadata["roi_shape"] == [config.ROI_HEIGHT, config.ROI_WIDTH, 3]
    assert pre_metadata["threshold"] == config.THRESHOLD
    assert pre_metadata["duration_ms"] >= 0
    pre_output = preprocessing_trace.end_kwargs["output"]
    assert pre_output["hand_detected"] is True
    assert pre_output["silhouette_shape"] == [config.IMAGE_SIZE, config.IMAGE_SIZE]
    assert isinstance(pre_output["contour_area"], float)
    serialized_pre = json.dumps(preprocessing_trace.end_kwargs, default=str)
    assert "roi_bgr" not in serialized_pre and "frame_bgr" not in serialized_pre
    assert "ndarray" not in serialized_pre

    feature_trace = client.traces[1]
    feature_metadata = feature_trace.end_kwargs["metadata"]
    assert feature_metadata["feature_type"] == "hog"
    assert feature_metadata["silhouette_shape"] == [config.IMAGE_SIZE, config.IMAGE_SIZE]
    assert feature_metadata["status"] == "ok"
    assert feature_trace.end_kwargs["output"] == {"feature_type": "hog", "feature_dim": config.HOG_FEATURE_DIM}
    assert "ndarray" not in json.dumps(feature_trace.end_kwargs, default=str)

    prediction_trace = client.traces[2]
    prediction_metadata = prediction_trace.end_kwargs["metadata"]
    assert prediction_metadata["model_id"] == "M1"
    assert prediction_metadata["feature_type"] == "pixels"
    assert prediction_metadata["classifier_type"] == "knn"
    assert prediction_metadata["expected_class"] == "thumbs_up"
    assert prediction_metadata["silhouette_shape"] == [config.IMAGE_SIZE, config.IMAGE_SIZE]
    assert prediction_metadata["status"] == "ok"
    prediction_output = prediction_trace.end_kwargs["output"]
    assert prediction_output == {
        "predicted_class": "fist",
        "expected_class": "thumbs_up",
        "model_id": "M1",
        "feature_type": "pixels",
        "status": "ok",
    }
    assert len(prediction_trace.children) == 1
    child = prediction_trace.children[0]
    assert child.name == "features.extract_feature_vector"
    assert child.ended is True
    assert child.end_kwargs["output"] == {"feature_type": "pixels", "feature_dim": config.PIXEL_FEATURE_DIM}


def test_evaluation_of_one_model_groups_predictions_into_one_trace(fake_opik):
    silhouette = synthetic_silhouette(0)

    class FakePixelsEstimator:
        def predict(self, matrix: np.ndarray) -> np.ndarray:
            assert matrix.shape[1] == config.PIXEL_FEATURE_DIM
            return np.zeros(matrix.shape[0], dtype=np.int64)

    metadata = {
        "model_id": "M1",
        "name": "Pixels bruts + k-NN",
        "feature_type": "pixels",
        "feature_dim": config.PIXEL_FEATURE_DIM,
        "classifier_type": "knn",
        "classifier_params": dict(config.KNN_PARAMS),
        "classes": list(config.CLASSES),
    }
    result = evaluate._evaluate_single_model(
        "M1",
        FakePixelsEstimator(),
        metadata,
        [silhouette, silhouette],
        np.array([0, 0], dtype=np.int64),
        config.CLASSES,
        ["a.png", "b.png"],
    )
    assert result["accuracy"] == 1.0
    # Les cinq classes sont prises en compte dans la moyenne macro : 1/5.
    assert result["macro_f1"] == pytest.approx(0.2)
    assert result["mean_inference_time_ms"] >= 0.0

    client = _active_client(fake_opik)
    assert len(client.traces) == 1
    trace = client.traces[0]
    assert trace.name == "evaluation.model"
    assert trace.children == []
    trace_metadata = trace.end_kwargs["metadata"]
    assert trace_metadata["model_id"] == "M1"
    assert trace_metadata["feature_type"] == "pixels"
    assert trace_metadata["classifier_params"] == dict(config.KNN_PARAMS)
    assert trace_metadata["test_samples"] == 2
    assert trace_metadata["classes"] == list(config.CLASSES)
    assert trace_metadata["expected_classes"] == ["fist"]
    assert trace_metadata["status"] == "ok"
    output = trace.end_kwargs["output"]
    assert output["model_id"] == "M1"
    assert output["accuracy"] == 1.0
    assert output["macro_f1"] == pytest.approx(0.2)
    assert output["misclassified_count"] == 0
    assert output["misclassified_preview"] == []
    assert output["top_confusions"] == []


def test_realtime_recognition_is_non_blocking_and_never_sends_images(fake_opik):
    block = threading.Event()
    release = threading.Event()
    entered = threading.Event()
    fake_opik.state["block_trace"] = block
    fake_opik.state["release_trace"] = release
    fake_opik.state["trace_entered"] = entered

    metadata = {
        "model_id": "M4",
        "name": "HOG + SVM (RBF)",
        "feature_type": "hog",
        "classifier_type": "svm",
        "feature_dim": config.HOG_FEATURE_DIM,
        "classes": list(config.CLASSES),
    }
    recognizer = app.RealtimeRecognizer(object(), metadata, predictor=lambda *_: "open_hand")
    silhouette = synthetic_silhouette(3)
    try:
        started = time.perf_counter()
        outcome = recognizer.process(silhouette, preprocessing_time_ms=2.5)
        elapsed = time.perf_counter() - started
        assert elapsed < 0.5, "la reconnaissance ne doit jamais attendre le réseau Opik"
        assert outcome.raw_gesture == "open_hand"
        assert outcome.hand_detected is True
        assert entered.wait(timeout=2.0)
        block.set()
        assert release.wait(timeout=2.0)
        trace = _wait_for_async_trace(fake_opik)
    finally:
        block.set()
        release.set()

    assert trace.name == "complete_recognition"
    assert trace.create_kwargs["tags"] == ["realtime"]
    create_metadata = trace.create_kwargs["metadata"]
    assert create_metadata["model_id"] == "M4"
    assert create_metadata["feature_type"] == "hog"
    assert create_metadata["predicted_class"] == "open_hand"
    assert create_metadata["status"] == "ok"
    assert create_metadata["duration_ms"] >= 0
    assert "expected_class" in create_metadata
    end_metadata = trace.end_kwargs["metadata"]
    assert end_metadata["status"] == "ok"
    assert trace.end_kwargs["output"]["predicted_class"] == "open_hand"

    children = {span.name: span for span in trace.children}
    assert set(children) == {"preprocessing", "prediction", "stabilization_command"}
    for span in children.values():
        assert span.ended is True
        assert span.end_kwargs["metadata"]["duration_ms"] >= 0
        assert span.end_kwargs["end_time"] >= span.create_kwargs["start_time"]
    assert children["preprocessing"].end_kwargs["output"] == {"hand_detected": True}
    assert children["preprocessing"].end_kwargs["metadata"]["roi_shape"] == [
        config.ROI_HEIGHT,
        config.ROI_WIDTH,
        3,
    ]
    prediction_span = children["prediction"]
    assert prediction_span.end_kwargs["metadata"]["model_id"] == "M4"
    assert prediction_span.end_kwargs["metadata"]["feature_type"] == "hog"
    assert prediction_span.end_kwargs["metadata"]["status"] == "ok"
    assert prediction_span.end_kwargs["output"]["predicted_class"] == "open_hand"
    assert prediction_span.end_kwargs["output"]["status"] == "ok"
    assert children["stabilization_command"].end_kwargs["output"]["confirmed_gesture"] is None

    serialized = json.dumps(
        [trace.create_kwargs, trace.end_kwargs, [span.end_kwargs for span in trace.children]],
        default=str,
    )
    assert "ndarray" not in serialized
    for forbidden in ("silhouette", "frame_bgr", "roi_bgr", "raw_image"):
        assert forbidden not in serialized


def test_realtime_prediction_error_is_traced_and_still_raised(fake_opik):
    metadata = {
        "model_id": "M4",
        "feature_type": "hog",
        "classifier_type": "svm",
        "feature_dim": config.HOG_FEATURE_DIM,
        "classes": list(config.CLASSES),
    }

    def failing_predictor(*_: object) -> str:
        raise RuntimeError("prédiction cassée")

    recognizer = app.RealtimeRecognizer(object(), metadata, predictor=failing_predictor)
    with pytest.raises(RuntimeError, match="prédiction cassée"):
        recognizer.process(synthetic_silhouette(3), preprocessing_time_ms=1.0)

    trace = _wait_for_async_trace(fake_opik)
    assert trace.name == "complete_recognition"
    assert trace.create_kwargs["tags"] == ["realtime", "error"]
    assert trace.end_kwargs["metadata"]["status"] == "error"
    assert trace.end_kwargs["metadata"]["error_type"] == "RuntimeError"
    assert "prédiction cassée" in trace.end_kwargs["metadata"]["error_message"]
    assert trace.end_kwargs["error_info"]["exception_type"] == "RuntimeError"
    children = {span.name: span for span in trace.children}
    assert set(children) == {"preprocessing", "prediction"}
    assert children["prediction"].end_kwargs["metadata"]["status"] == "error"
    assert children["prediction"].end_kwargs["error_info"]["exception_type"] == "RuntimeError"


def test_sdk_errors_are_absorbed_and_tracing_recovers(fake_opik):
    fake_opik.state["fail_trace"] = True
    with opik_tracker.track_span("operation", metadata={"step": 1}) as handle:
        assert isinstance(handle, opik_tracker._NoopHandle)
    tracker = opik_tracker.get_tracker()
    assert tracker.error is not None and "RuntimeError" in tracker.error
    assert isinstance(opik_tracker.get_tracker(), opik_tracker.OpikTracker)

    fake_opik.state["fail_trace"] = False
    with opik_tracker.track_span("operation-retablie", metadata={"step": 2}) as handle:
        assert not isinstance(handle, opik_tracker._NoopHandle)
        handle.set_output({"ok": True})
    client = _active_client(fake_opik)
    assert client.traces[-1].name == "operation-retablie"
    assert client.traces[-1].end_kwargs["metadata"]["status"] == "ok"

    fake_opik.state["fail_span"] = True
    with opik_tracker.track_trace("racine") as root_handle:
        assert not isinstance(root_handle, opik_tracker._NoopHandle)
        with opik_tracker.track_span("enfant") as child_handle:
            assert isinstance(child_handle, opik_tracker._NoopHandle)
    assert client.traces[-1].name == "racine"
    assert client.traces[-1].ended is True

    fake_opik.state["fail_flush"] = True
    assert opik_tracker.flush(timeout=1) is False


def test_traced_decorator_tolerates_builder_failures_and_propagates_business_errors(fake_opik):
    @opik_tracker.traced(
        "custom.ok",
        metadata_fn=lambda *args, **kwargs: 1 / 0,
        output_fn=lambda result, *args, **kwargs: 1 / 0,
    )
    def addition(first: int, second: int) -> int:
        return first + second

    @opik_tracker.traced("custom.failure", metadata_fn=lambda *args, **kwargs: {"step": "test"})
    def failing_operation() -> None:
        raise ValueError("erreur métier")

    assert addition(2, 3) == 5
    with pytest.raises(ValueError, match="erreur métier"):
        failing_operation()

    client = _active_client(fake_opik)
    ok_trace, failed_trace = client.traces
    assert ok_trace.name == "custom.ok"
    assert ok_trace.ended is True
    assert ok_trace.end_kwargs["metadata"]["status"] == "ok"
    assert "output" not in ok_trace.end_kwargs

    assert failed_trace.name == "custom.failure"
    assert failed_trace.ended is True
    assert failed_trace.end_kwargs["metadata"]["status"] == "error"
    assert failed_trace.end_kwargs["metadata"]["step"] == "test"
    assert failed_trace.end_kwargs["error_info"]["exception_type"] == "ValueError"
    assert "erreur métier" in failed_trace.end_kwargs["error_info"]["message"]
