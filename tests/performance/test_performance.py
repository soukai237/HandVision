"""Benchmarks informatifs du pipeline (aucun seuil bloquant)."""

from __future__ import annotations

import math
import statistics
import time

import numpy as np
import pytest
from conftest import make_empty_roi, make_hand_roi, synthetic_silhouette

import config
import features
import preprocessing
import train

pytestmark = pytest.mark.performance


def _time_ms(function, iterations: int) -> list[float]:
    """Exécute ``function`` et retourne les durées en millisecondes."""
    durations: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter()
        result = function()
        durations.append((time.perf_counter() - started) * 1000.0)
        assert result is not None
    return durations


def _mean_and_median(durations: list[float]) -> tuple[float, float]:
    return statistics.mean(durations), statistics.median(durations)


def test_benchmark_preprocessing_is_informative(capsys):
    background = preprocessing.calibrate_background(make_empty_roi())
    roi = make_hand_roi("open_hand")
    # Préchargement non mesuré.
    assert preprocessing.process_roi(roi, background).hand_detected is True

    def run_once():
        result = preprocessing.process_roi(
            roi,
            background,
            threshold=config.THRESHOLD,
            blur_kernel=config.GAUSSIAN_KERNEL,
            morph_kernel=config.MORPH_KERNEL,
            min_area=config.MIN_CONTOUR_AREA,
            output_size=config.IMAGE_SIZE,
            roi_origin=(config.ROI_X, config.ROI_Y),
        )
        assert result.hand_detected is True
        assert result.silhouette is not None
        assert result.silhouette.shape == (config.IMAGE_SIZE, config.IMAGE_SIZE)
        return result

    durations = _time_ms(run_once, iterations=12)
    mean_ms, median_ms = _mean_and_median(durations)
    assert len(durations) == 12
    assert all(math.isfinite(value) and value >= 0.0 for value in durations)
    print(
        f"\n[benchmark] prétraitement process_roi : moyenne={mean_ms:.3f} ms, "
        f"médiane={median_ms:.3f} ms (12 itérations)"
    )
    captured = capsys.readouterr()
    assert "process_roi" in captured.out


def test_benchmark_feature_extraction_pixels_and_hog_is_informative(capsys):
    silhouette = synthetic_silhouette(3)
    durations_pixels = _time_ms(lambda: features.extract_pixels(silhouette), iterations=20)
    durations_hog = _time_ms(lambda: features.extract_hog(silhouette), iterations=20)

    pixels_vector = features.extract_pixels(silhouette)
    hog_vector = features.extract_hog(silhouette)
    assert pixels_vector.shape == (config.PIXEL_FEATURE_DIM,)
    assert hog_vector.shape == (config.HOG_FEATURE_DIM,)
    assert np.all(np.isfinite(pixels_vector)) and np.all(np.isfinite(hog_vector))

    mean_pixels, median_pixels = _mean_and_median(durations_pixels)
    mean_hog, median_hog = _mean_and_median(durations_hog)
    for durations in (durations_pixels, durations_hog):
        assert len(durations) == 20
        assert all(math.isfinite(value) and value >= 0.0 for value in durations)
    print(
        f"\n[benchmark] caractéristiques : pixels moyenne={mean_pixels:.3f} ms "
        f"(médiane={median_pixels:.3f} ms) ; HOG moyenne={mean_hog:.3f} ms "
        f"(médiane={median_hog:.3f} ms) sur 20 itérations"
    )
    captured = capsys.readouterr()
    assert "caractéristiques" in captured.out


def test_benchmark_final_model_prediction_is_informative(capsys):
    final_joblib, final_metadata = config.final_model_paths()
    if not final_joblib.is_file() or not final_metadata.is_file():
        pytest.skip("Modèle final réel absent : benchmark d'inférence non exécuté.")
    estimator, metadata = train.load_model_with_metadata(final_joblib, final_metadata)
    silhouette = synthetic_silhouette(3, variant=0, participant_index=2)
    # Préchargement non chronométré (caches NumPy / sklearn).
    warmup = train.predict_gesture(estimator, metadata, silhouette)
    assert warmup in config.CLASSES

    durations = []
    for _ in range(25):
        started = time.perf_counter()
        prediction = train.predict_gesture(estimator, metadata, silhouette, expected_class=warmup)
        durations.append((time.perf_counter() - started) * 1000.0)
        assert prediction in config.CLASSES

    mean_ms, median_ms = _mean_and_median(durations)
    assert len(durations) == 25
    assert all(math.isfinite(value) and value >= 0.0 for value in durations)
    print(
        f"\n[benchmark] inférence finale {metadata['model_id']} ({metadata['name']}) : "
        f"moyenne={mean_ms:.3f} ms, médiane={median_ms:.3f} ms (25 itérations)"
    )
    captured = capsys.readouterr()
    assert "inférence finale" in captured.out
