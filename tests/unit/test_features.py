"""Tests unitaires de features.py (pixels bruts, HOG, matrices alignées, visualisation)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from conftest import synthetic_silhouette
from skimage.feature import hog as skimage_hog

import config
import features as ft


@pytest.fixture
def silhouette() -> np.ndarray:
    return synthetic_silhouette(3, variant=0, participant_index=0)


# ---------------------------------------------------------------------------
# Extracteurs individuels
# ---------------------------------------------------------------------------
def test_extract_pixels_returns_4096_values_between_0_and_1(silhouette):
    vector = ft.extract_pixels(silhouette)

    assert vector.shape == (config.PIXEL_FEATURE_DIM,) == (4096,)
    assert vector.dtype == np.float64
    assert float(vector.min()) == 0.0
    assert float(vector.max()) == 1.0
    assert np.array_equal(vector, silhouette.flatten() / 255.0)
    assert int(round(float(vector.sum()))) == int(np.count_nonzero(silhouette))
    assert np.all((vector >= 0.0) & (vector <= 1.0))


def test_extract_hog_returns_1764_features_matching_skimage(silhouette):
    vector = ft.extract_hog(silhouette, visualize=False)
    vector_array = np.asarray(vector)

    assert vector_array.shape == (config.HOG_FEATURE_DIM,) == (1764,)
    assert vector_array.dtype == np.float64
    assert np.all(np.isfinite(vector_array))
    assert float(np.linalg.norm(vector_array)) > 0.0

    expected = skimage_hog(
        silhouette.astype(np.float64) / 255.0,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
    )
    assert np.allclose(vector_array, expected)


def test_extract_hog_visualization_returns_feature_vector_and_64x64_image(silhouette):
    result = ft.extract_hog(silhouette, visualize=True)
    assert isinstance(result, tuple) and len(result) == 2
    vector, hog_image = result
    assert vector.shape == (1764,)
    assert hog_image.shape == (64, 64)
    assert np.all(np.isfinite(hog_image))
    assert float(hog_image.min()) >= 0.0
    assert float(hog_image.max()) > 0.0
    assert np.allclose(vector, ft.extract_hog(silhouette, visualize=False))


def test_extract_feature_vector_dispatch_and_errors(silhouette):
    assert np.array_equal(ft.extract_feature_vector(silhouette, "pixels"), ft.extract_pixels(silhouette))
    assert np.array_equal(ft.extract_feature_vector(silhouette, "hog"), ft.extract_hog(silhouette))
    with pytest.raises(ft.FeatureError):
        ft.extract_feature_vector(silhouette, "sift")
    assert ft.feature_dimension("pixels") == 4096
    assert ft.feature_dimension("hog") == 1764
    with pytest.raises(ft.FeatureError):
        ft.feature_dimension("autre")


def test_validate_silhouette_rejects_wrong_shape_dtype_and_values(silhouette):
    with pytest.raises(ft.FeatureError):
        ft.extract_pixels(np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ft.FeatureError):
        ft.extract_pixels(silhouette.astype(np.float64) / 255.0)
    non_binary = silhouette.copy()
    non_binary[0, 0] = 128
    with pytest.raises(ft.FeatureError):
        ft.extract_pixels(non_binary)
    with pytest.raises(ft.FeatureError):
        ft.extract_pixels(np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(ft.FeatureError):
        ft.extract_pixels("pas une image")  # type: ignore[arg-type]


def test_load_silhouette_valid_and_invalid_files(tmp_path):
    valid_path = tmp_path / "valid.png"
    silhouette = synthetic_silhouette(1, 0, 0)
    assert cv2.imwrite(str(valid_path), silhouette)
    loaded = ft.load_silhouette(valid_path)
    assert loaded.dtype == np.uint8 and np.array_equal(loaded, silhouette)
    assert np.array_equal(ft.load_silhouette(str(valid_path)), silhouette)

    wrong_dims = tmp_path / "wrong_dims.png"
    cv2.imwrite(str(wrong_dims), np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ft.FeatureError, match="forme"):
        ft.load_silhouette(wrong_dims)

    non_binary = tmp_path / "non_binary.png"
    array = np.zeros((64, 64), dtype=np.uint8)
    array[10:40, 20:40] = 128
    cv2.imwrite(str(non_binary), array)
    with pytest.raises(ft.FeatureError, match="binaire"):
        ft.load_silhouette(non_binary)

    empty = tmp_path / "empty.png"
    cv2.imwrite(str(empty), np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(ft.FeatureError, match="vide"):
        ft.load_silhouette(empty)

    corrupted = tmp_path / "corrupted.png"
    corrupted.write_bytes(b"ceci n'est pas une image PNG")
    with pytest.raises(ft.FeatureError, match="illisible"):
        ft.load_silhouette(corrupted)

    with pytest.raises(ft.FeatureError, match="introuvable"):
        ft.load_silhouette(tmp_path / "absent.png")


# ---------------------------------------------------------------------------
# Parcours du dataset et matrices alignées
# ---------------------------------------------------------------------------
def test_discover_samples_order_labels_and_participants(synthetic_dataset):
    records = ft.discover_samples(synthetic_dataset)

    assert len(records) == 3 * 5 * 2 == 30
    # participants triés, puis classes dans l'ordre de config.CLASSES, puis fichiers triés
    expected_keys = []
    for participant in config.PARTICIPANTS:
        for label, class_name in enumerate(config.CLASSES):
            for sample_index in range(2):
                session = f"s{sample_index + 1:02d}"
                expected_keys.append(
                    (participant, label, class_name, f"{participant}/{class_name}/{session}_{sample_index + 1:04d}.png")
                )
    actual_keys = [(r.participant, r.label, r.class_name, r.relative_path) for r in records]
    assert actual_keys == expected_keys
    assert all(record.path.is_file() for record in records)
    assert all(record.relative_path == record.relative_path.replace("\\", "/") for record in records)
    assert records[0].label == 0 and records[-1].label == 4


def test_discover_samples_errors_when_dataset_missing_or_incomplete(tmp_path):
    with pytest.raises(ft.FeatureError):
        ft.discover_samples(tmp_path / "absent")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ft.FeatureError):
        ft.discover_samples(empty)

    partial = tmp_path / "partial"
    fist_dir = partial / "participant_01" / "fist"
    fist_dir.mkdir(parents=True)
    assert cv2.imwrite(str(fist_dir / "s01_0001.png"), synthetic_silhouette(0, 0, 0))
    with pytest.raises(ft.FeatureError, match="classe manquant"):
        ft.discover_samples(partial)

    for class_name in config.CLASSES:
        (partial / "participant_01" / class_name).mkdir(exist_ok=True)
    (fist_dir / "s01_0001.png").unlink()
    with pytest.raises(ft.FeatureError, match="Aucune image PNG"):
        ft.discover_samples(partial)


def test_build_feature_matrices_alignment_and_values(synthetic_dataset):
    bundle = ft.build_feature_matrices(synthetic_dataset)
    records = ft.discover_samples(synthetic_dataset)

    assert bundle.X_pixels.shape == (30, 4096)
    assert bundle.X_hog.shape == (30, 1764)
    assert bundle.y.shape == (30,)
    assert bundle.participants.shape == (30,)
    assert bundle.image_paths.shape == (30,)
    assert bundle.X_pixels.dtype == np.float64 and bundle.X_hog.dtype == np.float64
    assert bundle.y.dtype == np.int64
    assert bundle.participants.tolist() == [record.participant for record in records]
    assert bundle.image_paths.tolist() == [record.relative_path for record in records]
    assert bundle.y.tolist() == [record.label for record in records]
    assert set(bundle.participants.tolist()) == set(config.PARTICIPANTS)
    assert len(bundle.dataset_fingerprint) == 64

    # vérification directe de l'alignement sur deux indices différents
    for index in (0, 13, 29):
        image = ft.load_silhouette(records[index].path)
        assert np.array_equal(bundle.X_pixels[index], ft.extract_pixels(image))
        assert np.array_equal(bundle.X_hog[index], ft.extract_hog(image))
        assert bundle.y[index] == records[index].label


def test_save_and_load_feature_matrices_with_metadata(synthetic_dataset, tmp_path):
    bundle = ft.build_feature_matrices(synthetic_dataset)
    output_dir = tmp_path / "features"
    written = ft.save_feature_matrices(bundle, output_dir)

    expected_files = {"X_pixels", "X_hog", "y", "participants", "image_paths", "metadata"}
    assert set(written) == expected_files
    for path in written.values():
        assert path.is_file()
    metadata = json.loads(written["metadata"].read_text(encoding="utf-8"))
    assert metadata["classes"] == list(config.CLASSES)
    assert metadata["num_samples"] == 30
    assert metadata["shapes"]["X_pixels"] == [30, 4096]
    assert metadata["shapes"]["X_hog"] == [30, 1764]
    assert metadata["feature_dims"] == {"pixels": 4096, "hog": 1764}
    assert metadata["feature_params"]["hog"]["orientations"] == 9
    assert metadata["feature_params"]["hog"]["pixels_per_cell"] == [8, 8]
    assert metadata["feature_params"]["hog"]["cells_per_block"] == [2, 2]
    assert metadata["feature_params"]["hog"]["block_norm"] == "L2-Hys"
    assert metadata["dataset_fingerprint"] == bundle.dataset_fingerprint
    assert "created_at" in metadata

    reloaded = ft.load_feature_matrices(output_dir)
    assert np.array_equal(reloaded.X_pixels, bundle.X_pixels)
    assert np.array_equal(reloaded.X_hog, bundle.X_hog)
    assert np.array_equal(reloaded.y, bundle.y)
    assert reloaded.participants.tolist() == bundle.participants.tolist()
    assert reloaded.image_paths.tolist() == bundle.image_paths.tolist()
    assert reloaded.dataset_fingerprint == bundle.dataset_fingerprint


def test_load_feature_matrices_detects_missing_or_corrupted_cache(synthetic_dataset, tmp_path):
    output_dir = tmp_path / "features"
    with pytest.raises(ft.FeatureError):
        ft.load_feature_matrices(output_dir)

    bundle = ft.build_feature_matrices(synthetic_dataset)
    ft.save_feature_matrices(bundle, output_dir)

    metadata_path = output_dir / "feature_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["classes"] = ["fist"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ft.FeatureError, match="classes"):
        ft.load_feature_matrices(output_dir)

    ft.save_feature_matrices(bundle, output_dir)
    np.save(output_dir / "y.npy", bundle.y[:-1])
    with pytest.raises(ft.FeatureError, match="Forme incohérente"):
        ft.load_feature_matrices(output_dir)

    metadata_path.write_text("{pas du json", encoding="utf-8")
    with pytest.raises(ft.FeatureError, match="illisibles"):
        ft.load_feature_matrices(output_dir)


def test_dataset_fingerprint_changes_when_an_image_changes(synthetic_dataset):
    records = ft.discover_samples(synthetic_dataset)
    first_fingerprint = ft.compute_dataset_fingerprint(records)
    changed_file = synthetic_dataset / "participant_01" / "fist" / "s02_0002.png"
    cv2.imwrite(str(changed_file), synthetic_silhouette(0, variant=5, participant_index=2))
    second_fingerprint = ft.compute_dataset_fingerprint(ft.discover_samples(synthetic_dataset))
    assert first_fingerprint != second_fingerprint


# ---------------------------------------------------------------------------
# Visualisation HOG
# ---------------------------------------------------------------------------
def test_save_hog_visualization_creates_readable_figure(silhouette, tmp_path):
    output_path = tmp_path / "hog_test.png"
    saved = ft.save_hog_visualization(silhouette, output_path, title="HOG test")
    assert saved == output_path
    assert output_path.is_file() and output_path.stat().st_size > 1000
    image = cv2.imread(str(output_path))
    assert image is not None and image.ndim == 3
    with pytest.raises(ft.FeatureError):
        ft.save_hog_visualization(np.zeros((10, 10), dtype=np.uint8), tmp_path / "bad.png")


def test_generate_hog_visualizations_for_each_gesture(synthetic_dataset, tmp_path):
    figures_dir = tmp_path / "figures"
    screenshots_dir = tmp_path / "screenshots"
    saved = ft.generate_hog_visualizations(synthetic_dataset, figures_dir, screenshots_dir)

    assert [path.name for path in saved] == [f"hog_{name}.png" for name in config.CLASSES]
    for class_name in config.CLASSES:
        figure = figures_dir / f"hog_{class_name}.png"
        screenshot = screenshots_dir / f"hog_{class_name}.png"
        assert figure.is_file() and figure.stat().st_size > 1000
        assert screenshot.is_file() and screenshot.read_bytes() == figure.read_bytes()
        assert cv2.imread(str(figure)) is not None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_features_cli_on_missing_dataset_returns_error(tmp_path, capsys):
    exit_code = ft.main(["--dataset", str(tmp_path / "absent")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Erreur" in captured.err


def test_features_cli_success_builds_matrices_and_visualizations(synthetic_dataset, tmp_path, capsys):
    output_dir = tmp_path / "features"
    figures_dir = tmp_path / "figures"
    screenshots_dir = tmp_path / "screenshots"
    exit_code = ft.main(
        [
            "--dataset",
            str(synthetic_dataset),
            "--output-dir",
            str(output_dir),
            "--figures-dir",
            str(figures_dir),
            "--screenshots-dir",
            str(screenshots_dir),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "30" in captured.out
    assert "4096" in captured.out and "1764" in captured.out
    assert (output_dir / "X_pixels.npy").is_file()
    assert (output_dir / "X_hog.npy").is_file()
    assert (output_dir / "feature_metadata.json").is_file()
    assert len(list(figures_dir.glob("hog_*.png"))) == 5
    assert len(list(screenshots_dir.glob("hog_*.png"))) == 5


pytestmark = pytest.mark.unit
