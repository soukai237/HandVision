"""Tests unitaires de preprocessing.py (ROI, segmentation, morphologie, normalisation)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from conftest import (
    BG_VALUE,
    HAND_VALUE,
    make_empty_roi,
    make_frame_with_roi,
    make_hand_roi,
)

import config
import preprocessing as pp


# ---------------------------------------------------------------------------
# Acquisition, ROI et prétraitement
# ---------------------------------------------------------------------------
def test_extract_roi_is_numpy_slice_without_annotation():
    frame = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
    x, y, w, h = config.ROI
    frame[y : y + h, x : x + w] = 123
    frame[0, 0] = 255

    roi = pp.extract_roi(frame)

    assert roi.shape == (300, 300, 3)
    assert np.array_equal(roi, frame[y : y + h, x : x + w])
    assert np.shares_memory(roi, frame)  # slicing NumPy, pas de copie annotée
    assert int(roi[0, 0, 0]) == 123  # le pixel (0,0) hors ROI n'est pas inclus


def test_extract_roi_rejects_invalid_frame_or_out_of_bounds_roi():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with pytest.raises(pp.PreprocessingError):
        pp.extract_roi(np.zeros((480, 640), dtype=np.uint8))
    with pytest.raises(pp.PreprocessingError):
        pp.extract_roi(frame, roi=(500, 100, 300, 300))
    with pytest.raises(pp.PreprocessingError):
        pp.extract_roi(frame, roi=(10, 10, 0, 50))


def test_draw_roi_returns_annotated_copy_without_mutating_input():
    frame = np.full((480, 640, 3), BG_VALUE, dtype=np.uint8)
    original = frame.copy()
    x, y, w, h = config.ROI
    color = (0, 220, 0)

    annotated = pp.draw_roi(frame, color=color)

    assert np.array_equal(frame, original)  # entrée intacte
    assert not np.array_equal(annotated, frame)
    assert tuple(int(v) for v in annotated[y, x]) == color
    assert tuple(int(v) for v in annotated[y, x + w - 1]) == color
    # l'intérieur de la ROI n'est pas peint
    assert tuple(int(v) for v in annotated[y + h // 2, x + w // 2]) == (BG_VALUE, BG_VALUE, BG_VALUE)


def test_draw_roi_rejects_out_of_bounds_roi():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with pytest.raises(pp.PreprocessingError):
        pp.draw_roi(frame, roi=(400, 400, 300, 300))


def test_preprocess_gray_roi_matches_cvtcolor_and_gaussian_blur():
    roi = make_hand_roi("open_hand")
    for kernel in (3, 5):
        result = pp.preprocess_gray_roi(roi, blur_kernel=kernel)
        expected = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (kernel, kernel), 0)
        assert result.shape == (300, 300)
        assert result.dtype == np.uint8
        assert np.array_equal(result, expected)
        # le flou crée bien des niveaux intermédiaires aux frontières
        assert int(result.min()) < HAND_VALUE
        assert int(result.max()) > BG_VALUE


def test_preprocess_gray_roi_rejects_even_kernel_and_bad_inputs():
    roi = make_empty_roi()
    with pytest.raises(pp.PreprocessingError):
        pp.preprocess_gray_roi(roi, blur_kernel=4)
    with pytest.raises(pp.PreprocessingError):
        pp.preprocess_gray_roi(np.zeros((300, 300), dtype=np.uint8))
    with pytest.raises(pp.PreprocessingError):
        pp.preprocess_gray_roi(roi.astype(np.float32))


def test_calibrate_background_returns_processed_gray_reference(empty_roi):
    background = pp.calibrate_background(empty_roi, blur_kernel=5)
    assert background.shape == (300, 300)
    assert background.dtype == np.uint8
    assert np.all(background == BG_VALUE)
    assert np.array_equal(background, pp.preprocess_gray_roi(empty_roi, blur_kernel=5))
    with pytest.raises(pp.PreprocessingError):
        pp.calibrate_background(empty_roi, blur_kernel=2)


def test_resize_frame_to_expected_handles_resolution_and_rejects_empty():
    small = np.zeros((240, 320, 3), dtype=np.uint8)
    resized = pp.resize_frame_to_expected(small)
    assert resized.shape == (480, 640, 3)
    correct = np.zeros((480, 640, 3), dtype=np.uint8)
    assert pp.resize_frame_to_expected(correct) is correct
    with pytest.raises(pp.CameraError):
        pp.resize_frame_to_expected(np.zeros((0, 0, 3), dtype=np.uint8))


def test_open_camera_rejects_negative_index_without_touching_hardware():
    with pytest.raises(pp.CameraError):
        pp.open_camera(-1)


# ---------------------------------------------------------------------------
# Seuillage, morphologie et plus grand contour
# ---------------------------------------------------------------------------
def test_threshold_difference_strictly_greater_than_threshold():
    difference = np.array([[0, 10, 15, 30, 31, 50, 51, 255]], dtype=np.uint8)
    mask_15 = pp.threshold_difference(difference, 15)
    mask_30 = pp.threshold_difference(difference, 30)
    mask_50 = pp.threshold_difference(difference, 50)
    assert mask_15.tolist() == [[0, 0, 0, 255, 255, 255, 255, 255]]
    assert mask_30.tolist() == [[0, 0, 0, 0, 255, 255, 255, 255]]
    assert mask_50.tolist() == [[0, 0, 0, 0, 0, 0, 255, 255]]
    assert set(np.unique(mask_30).tolist()) <= {0, 255}
    with pytest.raises(pp.PreprocessingError):
        pp.threshold_difference(difference, -1)
    with pytest.raises(pp.PreprocessingError):
        pp.threshold_difference(difference, 256)
    with pytest.raises(pp.PreprocessingError):
        pp.threshold_difference(np.zeros((2, 2, 2), dtype=np.uint8), 30)


def test_compute_difference_and_dimension_mismatch():
    first = np.full((10, 10), 80, dtype=np.uint8)
    second = np.full((10, 10), 30, dtype=np.uint8)
    assert np.all(pp.compute_difference(first, second) == 50)
    with pytest.raises(pp.PreprocessingError):
        pp.compute_difference(first, np.full((9, 10), 30, dtype=np.uint8))
    with pytest.raises(pp.PreprocessingError):
        pp.compute_difference(first, None)  # type: ignore[arg-type]


def test_clean_mask_opening_removes_noise_closing_fills_small_hole():
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(mask, (30, 30), (89, 89), 255, cv2.FILLED)
    mask[60, 60] = 0  # trou d'un pixel
    mask[5, 5] = 255  # bruit isolé
    mask[5, 114] = 255

    cleaned = pp.clean_mask(mask, kernel_size=3)

    assert cleaned.dtype == np.uint8 and cleaned.shape == mask.shape
    assert int(cleaned[5, 5]) == 0
    assert int(cleaned[5, 114]) == 0
    assert int(cleaned[60, 60]) == 255  # petit trou comblé par la fermeture
    assert int(cleaned[60, 40]) == 255
    assert set(np.unique(cleaned).tolist()) <= {0, 255}


def test_clean_mask_preserves_gap_between_fingers():
    mask = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(mask, (30, 20), (49, 90), 255, cv2.FILLED)
    cv2.rectangle(mask, (57, 20), (76, 90), 255, cv2.FILLED)  # espace de 7 pixels
    cleaned = pp.clean_mask(mask, kernel_size=3)
    assert int(cleaned[55, 53]) == 0  # l'espace entre les doigts n'est pas comblé
    assert int(cleaned[55, 40]) == 255
    assert int(cleaned[55, 66]) == 255
    cleaned5 = pp.clean_mask(mask, kernel_size=5)
    assert int(cleaned5[55, 53]) == 0


def test_clean_mask_validates_inputs():
    mask = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(pp.PreprocessingError):
        pp.clean_mask(mask, kernel_size=4)
    with pytest.raises(pp.PreprocessingError):
        pp.clean_mask(mask.astype(bool))
    with pytest.raises(pp.PreprocessingError):
        pp.clean_mask(np.full((10, 10), 128, dtype=np.uint8))


def test_extract_hand_contour_keeps_only_largest_region_and_applies_min_area():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (59, 59), 255, cv2.FILLED)  # petite région (1600 px)
    cv2.rectangle(mask, (100, 70), (179, 169), 255, cv2.FILLED)  # grande région (8000 px)

    extraction = pp.extract_hand_contour(mask, min_area=1000)

    assert extraction.hand_detected is True
    assert extraction.largest_contour is not None
    assert extraction.bbox is not None
    assert extraction.area > 7000
    bx, by, bw, bh = extraction.bbox
    assert (bx, by) == pytest.approx((100, 70), abs=1)
    assert bw == pytest.approx(80, abs=2) and bh == pytest.approx(100, abs=2)
    # la petite région est exclue du masque retenu
    assert int(extraction.contour_mask[30, 30]) == 0
    assert int(extraction.contour_mask[120, 140]) == 255
    assert np.count_nonzero(extraction.contour_mask) == 80 * 100
    assert 7000 < extraction.area <= 80 * 100  # cv2.contourArea exclut le contour du bord

    rejected = pp.extract_hand_contour(mask, min_area=9000)
    assert rejected.hand_detected is False
    assert rejected.largest_contour is None
    assert rejected.bbox is None
    assert np.count_nonzero(rejected.contour_mask) == 0
    assert rejected.area > 7000  # aire du plus grand candidat conservée pour diagnostic

    empty = pp.extract_hand_contour(np.zeros((50, 50), dtype=np.uint8), min_area=10)
    assert empty.hand_detected is False and empty.area == 0.0


def test_extract_hand_contour_validates_mask_and_min_area():
    with pytest.raises(pp.PreprocessingError):
        pp.extract_hand_contour(np.zeros((20, 20), dtype=np.uint8), min_area=-1)
    with pytest.raises(pp.PreprocessingError):
        pp.extract_hand_contour(np.zeros((20, 20), dtype=np.uint8), min_area=True)
    with pytest.raises(pp.PreprocessingError):
        pp.extract_hand_contour(np.zeros((20, 20, 3), dtype=np.uint8))


# ---------------------------------------------------------------------------
# Normalisation 64 x 64
# ---------------------------------------------------------------------------
def test_normalize_silhouette_example_120x200_gives_38x64_centered_by_13():
    silhouette = np.zeros((250, 250), dtype=np.uint8)
    silhouette[20:220, 60:180] = 255  # 120 x 200
    normalized = pp.normalize_silhouette(silhouette, output_size=64)

    assert normalized.shape == (64, 64)
    assert normalized.dtype == np.uint8
    assert set(np.unique(normalized).tolist()) <= {0, 255}
    ys, xs = np.nonzero(normalized)
    assert xs.min() == 13 and xs.max() == 50  # largeur 38, 13 pixels noirs à gauche/droite
    assert ys.min() == 0 and ys.max() == 63  # hauteur 64
    assert normalized.shape[1] - 1 - xs.max() == 13
    assert np.all(normalized[:, :13] == 0)
    assert np.all(normalized[:, 51:] == 0)
    assert np.all(normalized[:, 13:51] == 255)


def test_normalize_silhouette_wide_shape_preserves_aspect_ratio():
    silhouette = np.zeros((200, 260), dtype=np.uint8)
    silhouette[40:160, 30:230] = 255  # 200 x 120
    normalized = pp.normalize_silhouette(silhouette, output_size=64)
    ys, xs = np.nonzero(normalized)
    assert (ys.min(), ys.max()) == (13, 50)  # hauteur 38
    assert (xs.min(), xs.max()) == (0, 63)  # largeur 64
    assert normalized.shape == (64, 64)


def test_normalize_silhouette_keeps_binary_values_and_centers_odd_padding():
    silhouette = np.zeros((20, 20), dtype=np.uint8)
    silhouette[5:15, 0:5] = 255  # 10 x 5 -> 64 x 32 (50 de marge, 25 de chaque côté)
    normalized = pp.normalize_silhouette(silhouette, output_size=64)
    ys, xs = np.nonzero(normalized)
    assert xs.min() == 16 and xs.max() == 47
    assert ys.min() == 0 and ys.max() == 63
    # cas de marge impaire : la silhouette reste centrée à un pixel près
    silhouette2 = np.zeros((11, 10), dtype=np.uint8)
    silhouette2[0:10, 0:10] = 255  # 10 x 10 -> 64 x 64, aucun padding
    normalized2 = pp.normalize_silhouette(silhouette2, output_size=64)
    assert np.all(normalized2 == 255)
    silhouette3 = np.zeros((7, 7), dtype=np.uint8)
    silhouette3[0:7, 0:1] = 255  # 1 x 7 -> 9 x 64 (arrondi 64/7=9.14 -> 9)
    normalized3 = pp.normalize_silhouette(silhouette3, output_size=64)
    ys3, xs3 = np.nonzero(normalized3)
    assert (ys3.min(), ys3.max()) == (0, 63)
    assert xs3.max() - xs3.min() + 1 == 9


def test_normalize_silhouette_rejects_empty_non_binary_and_bad_output_size():
    with pytest.raises(pp.PreprocessingError):
        pp.normalize_silhouette(np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(pp.PreprocessingError):
        pp.normalize_silhouette(np.full((64, 64), 128, dtype=np.uint8))
    with pytest.raises(pp.PreprocessingError):
        pp.normalize_silhouette(np.full((64, 64), 255, dtype=np.uint8), output_size=0)
    with pytest.raises(pp.PreprocessingError):
        pp.normalize_silhouette(np.zeros((64, 64, 3), dtype=np.uint8))


# ---------------------------------------------------------------------------
# Pipeline complet
# ---------------------------------------------------------------------------
def test_process_roi_full_pipeline_produces_all_stages(calibrated_background):
    roi = make_hand_roi("open_hand")
    result = pp.process_roi(roi, calibrated_background)

    assert result.hand_detected is True
    assert result.silhouette is not None
    assert result.roi_bgr is roi
    assert result.preprocessed_gray.shape == (300, 300)
    assert result.difference.shape == (300, 300)
    assert result.mask_before_morphology.shape == (300, 300)
    assert result.mask_after_morphology.shape == (300, 300)
    assert result.retained_contour_mask.shape == (300, 300)
    assert result.silhouette.shape == (64, 64)
    assert set(np.unique(result.silhouette).tolist()) <= {0, 255}
    assert result.largest_contour is not None
    assert result.bbox is not None
    assert result.contour_area > config.MIN_CONTOUR_AREA
    assert result.roi_origin == (0, 0)
    assert pp.validate_segmentation_quality(result) == []
    # le masque retenu est inclus dans le masque nettoyé après morphologie
    assert np.count_nonzero(result.retained_contour_mask) <= np.count_nonzero(result.mask_after_morphology)
    assert np.all(result.mask_after_morphology[result.retained_contour_mask == 255] == 255)
    assert np.count_nonzero(result.mask_before_morphology) > 0


def test_process_frame_extracts_roi_and_maps_contour_origin(calibrated_background):
    frame = make_frame_with_roi(make_hand_roi("fist"))
    original = frame.copy()
    result = pp.process_frame(frame, calibrated_background)

    assert result.hand_detected is True
    assert result.roi_origin == (config.ROI_X, config.ROI_Y)
    assert np.array_equal(result.roi_bgr, frame[config.ROI_Y : config.ROI_Y + 300, config.ROI_X : config.ROI_X + 300])

    annotated = pp.draw_result_on_frame(frame, result)
    assert np.array_equal(frame, original)  # aucune mutation de la frame
    x, y, w, h = config.ROI
    assert tuple(int(v) for v in annotated[y, x]) == (0, 220, 0)
    # le contour est dessiné à l'intérieur de la zone ROI (couleur contour)
    roi_part = annotated[y : y + h, x : x + w]
    contour_color = np.array([0, 255, 255], dtype=np.uint8)
    assert np.any(np.all(roi_part == contour_color, axis=2))


def test_process_roi_with_empty_roi_reports_no_hand(calibrated_background, empty_roi):
    result = pp.process_roi(empty_roi, calibrated_background)

    assert result.hand_detected is False
    assert result.silhouette is None
    assert result.largest_contour is None
    assert result.bbox is None
    assert np.count_nonzero(result.mask_before_morphology) == 0
    assert np.count_nonzero(result.retained_contour_mask) == 0
    reasons = pp.validate_segmentation_quality(result)
    assert reasons and "aucune main" in reasons[0]


def test_process_roi_requires_valid_calibrated_background():
    roi = make_empty_roi()
    with pytest.raises(pp.PreprocessingError, match="non calibré"):
        pp.process_roi(roi, None)  # type: ignore[arg-type]
    with pytest.raises(pp.PreprocessingError):
        pp.process_roi(roi, np.zeros((100, 100), dtype=np.uint8))
    with pytest.raises(pp.PreprocessingError):
        pp.process_roi(roi, np.zeros((300, 300, 3), dtype=np.uint8))


def test_parameter_variants_thresholds_15_30_50_and_kernels_3_5(calibrated_background):
    roi = make_hand_roi("open_hand")
    foreground_counts = []
    for threshold in (15, 30, 50):
        for blur_kernel in (3, 5):
            for morph_kernel in (3, 5):
                result = pp.process_roi(
                    roi,
                    calibrated_background,
                    threshold=threshold,
                    blur_kernel=blur_kernel,
                    morph_kernel=morph_kernel,
                )
                assert result.hand_detected is True
                assert result.silhouette is not None
                assert result.silhouette.shape == (64, 64)
                if blur_kernel == 5 and morph_kernel == 3:
                    foreground_counts.append(int(np.count_nonzero(result.mask_before_morphology)))
    # un seuil plus élevé ne peut pas augmenter le nombre de pixels de différence retenus
    assert foreground_counts[0] >= foreground_counts[1] >= foreground_counts[2]
    assert foreground_counts[0] > foreground_counts[2]  # les gradients de bord sont éliminés à T=50


def test_validate_segmentation_quality_rejects_clipped_and_oversized(calibrated_background, empty_roi):
    clipped = pp.process_roi(make_hand_roi("fist", center=(22, 150)), calibrated_background)
    assert clipped.hand_detected is True
    assert clipped.bbox is not None and clipped.bbox[0] <= config.CLIP_MARGIN_PX
    reasons = pp.validate_segmentation_quality(clipped)
    assert "main coupee par le bord de la ROI" in reasons

    oversized_roi = empty_roi.copy()
    oversized_roi[10:290, 10:290] = (HAND_VALUE,) * 3
    oversized = pp.process_roi(oversized_roi, calibrated_background)
    assert oversized.hand_detected is True
    oversized_reasons = pp.validate_segmentation_quality(oversized)
    assert any("trop grande" in reason for reason in oversized_reasons)

    assert pp.validate_segmentation_quality(None) == ["resultat de segmentation invalide"]  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Visualisation des étapes
# ---------------------------------------------------------------------------
def test_render_stage_panel_dimensions_placeholders_and_high_resolution(calibrated_background, empty_roi):
    hand_result = pp.process_roi(make_hand_roi("two_fingers"), calibrated_background)
    no_hand_result = pp.process_roi(empty_roi, calibrated_background)

    panel = pp.render_stage_panel(hand_result, tile_size=220, columns=3)
    waiting = pp.render_stage_panel(None, tile_size=220, columns=3)
    no_hand = pp.render_stage_panel(no_hand_result, tile_size=220, columns=3)
    high_res = pp.render_stage_panel(hand_result, tile_size=300, columns=3)

    assert panel.shape == (440, 660, 3) and panel.dtype == np.uint8
    assert waiting.shape == (440, 660, 3)
    assert no_hand.shape == (440, 660, 3)
    assert high_res.shape == (600, 900, 3)
    assert not np.array_equal(panel, waiting)
    assert not np.array_equal(panel, no_hand)
    # six tuiles distinctes attendues pour un résultat avec main
    assert len(np.unique(panel.reshape(-1, 3), axis=0)) > 10
    with pytest.raises(pp.PreprocessingError):
        pp.render_stage_panel(hand_result, tile_size=50)
    with pytest.raises(pp.PreprocessingError):
        pp.render_stage_panel(hand_result, columns=0)


pytestmark = pytest.mark.unit
