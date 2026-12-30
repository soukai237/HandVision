from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

import config
import preprocessing

pytestmark = [
    pytest.mark.webcam,
    pytest.mark.skipif(
        os.environ.get("HAND_GESTURE_RUN_WEBCAM", "").strip().lower() not in {"1", "true", "yes", "oui"},
        reason="Test webcam manuel optionnel désactivé (définir HAND_GESTURE_RUN_WEBCAM=1).",
    ),
]


def test_manual_webcam_protocol_detects_hand_and_returns_binary_silhouette():
    camera_index = int(os.environ.get("HAND_GESTURE_CAMERA_INDEX", str(config.CAMERA_INDEX)))
    camera = None
    try:
        camera = preprocessing.open_camera(camera_index)
        input("Étape 1/2 : laissez la ROI vide et le fond uniforme, puis appuyez sur Entrée... ")
        empty_frame = preprocessing.read_camera_frame(camera)
        empty_roi = preprocessing.extract_roi(empty_frame)
        background = preprocessing.calibrate_background(empty_roi)

        input("Étape 2/2 : placez une main ouverte dans la ROI, puis appuyez sur Entrée... ")
        detected = None
        for _ in range(60):
            frame = preprocessing.read_camera_frame(camera)
            result = preprocessing.process_roi(
                preprocessing.extract_roi(frame),
                background,
                threshold=config.THRESHOLD,
                blur_kernel=config.GAUSSIAN_KERNEL,
                morph_kernel=config.MORPH_KERNEL,
                min_area=config.MIN_CONTOUR_AREA,
                output_size=config.IMAGE_SIZE,
                roi_origin=(config.ROI_X, config.ROI_Y),
            )
            if result.hand_detected and result.silhouette is not None:
                detected = result
                break
        assert detected is not None, "Aucune main détectée dans la ROI pendant le protocole manuel."
        assert detected.silhouette is not None
        assert detected.silhouette.shape == (config.IMAGE_SIZE, config.IMAGE_SIZE)
        assert detected.silhouette.dtype == np.uint8
        assert set(np.unique(detected.silhouette).tolist()) <= {0, 255}
    finally:
        if camera is not None:
            cv2.destroyAllWindows()
            camera.release()
