"""Fixtures et fabriques synthétiques réservées aux tests unitaires.

IMPORTANT : les images synthétiques créées ici servent uniquement à tester le
code dans des dossiers temporaires (``tmp_path``). Elles ne constituent jamais
le dataset réel du projet et ne sont jamais écrites dans ``dataset/``,
``models/`` ou ``results/``.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
import preprocessing  # noqa: E402

BG_VALUE = 40
HAND_VALUE = 235


# ---------------------------------------------------------------------------
# Scènes synthétiques ROI / frame pour le pipeline de segmentation
# ---------------------------------------------------------------------------
def make_empty_roi(
    width: int = config.ROI_WIDTH,
    height: int = config.ROI_HEIGHT,
    background_value: int = BG_VALUE,
) -> np.ndarray:
    """ROI vide uniforme (arrière-plan synthétique)."""
    return np.full((height, width, 3), int(background_value), dtype=np.uint8)


def _draw_local_hand(class_name: str) -> np.ndarray:
    """Dessine une forme de « main » sur un canevas local 160 x 160."""
    local = np.zeros((160, 160), dtype=np.uint8)
    if class_name == "fist":
        cv2.ellipse(local, (80, 86), (40, 44), 0, 0, 360, 255, cv2.FILLED)
    elif class_name == "one_finger":
        cv2.rectangle(local, (52, 74), (108, 130), 255, cv2.FILLED)
        cv2.rectangle(local, (70, 20), (90, 86), 255, cv2.FILLED)
    elif class_name == "two_fingers":
        cv2.rectangle(local, (46, 78), (114, 130), 255, cv2.FILLED)
        cv2.rectangle(local, (57, 24), (75, 88), 255, cv2.FILLED)
        cv2.rectangle(local, (85, 24), (103, 88), 255, cv2.FILLED)
    elif class_name == "open_hand":
        cv2.rectangle(local, (48, 82), (114, 132), 255, cv2.FILLED)
        for x, top in ((40, 58), (56, 36), (72, 26), (88, 36), (104, 58)):
            cv2.rectangle(local, (x, top), (x + 12, 90), 255, cv2.FILLED)
    elif class_name == "thumbs_up":
        cv2.rectangle(local, (62, 60), (118, 130), 255, cv2.FILLED)
        cv2.rectangle(local, (34, 22), (62, 82), 255, cv2.FILLED)
    else:
        raise ValueError(f"Forme de main synthétique inconnue : {class_name!r}")
    return local


def make_hand_roi(
    class_name: str = "open_hand",
    center: tuple[float, float] = (150.0, 150.0),
    scale: float = 1.0,
    angle: float = 0.0,
    *,
    width: int = config.ROI_WIDTH,
    height: int = config.ROI_HEIGHT,
    background_value: int = BG_VALUE,
    hand_value: int = HAND_VALUE,
) -> np.ndarray:
    """ROI BGR contenant une main synthétique claire sur fond sombre."""
    local = _draw_local_hand(class_name)
    rad = np.deg2rad(float(angle))
    cos_v, sin_v = float(np.cos(rad)), float(np.sin(rad))
    cx, cy = float(center[0]), float(center[1])
    tx = cx - float(scale) * (cos_v * 80.0 - sin_v * 80.0)
    ty = cy - float(scale) * (sin_v * 80.0 + cos_v * 80.0)
    matrix = np.array(
        [[scale * cos_v, -scale * sin_v, tx], [scale * sin_v, scale * cos_v, ty]],
        dtype=np.float32,
    )
    mask = cv2.warpAffine(local, matrix, (width, height), flags=cv2.INTER_LINEAR)
    roi = np.full((height, width, 3), int(background_value), dtype=np.uint8)
    roi[mask > 127] = (int(hand_value),) * 3
    return roi


def make_frame_with_roi(roi_bgr: np.ndarray, frame_value: int = BG_VALUE) -> np.ndarray:
    """Place une ROI 300 x 300 dans une frame 640 x 480 à la position config.ROI."""
    x, y, w, h = config.ROI
    frame = np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), int(frame_value), dtype=np.uint8)
    if roi_bgr.shape != (h, w, 3):
        raise ValueError(f"ROI de forme inattendue : {roi_bgr.shape}")
    frame[y : y + h, x : x + w] = roi_bgr
    return frame


# ---------------------------------------------------------------------------
# Silhouettes 64 x 64 synthétiques pour tester dataset / caractéristiques / modèles
# ---------------------------------------------------------------------------
def synthetic_silhouette(label: int, variant: int = 0, participant_index: int = 0) -> np.ndarray:
    """Silhouette binaire 64 x 64 synthétique (motif différent par classe et variante)."""
    image = np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.uint8)
    dx = ((participant_index * 5 + variant * 2) % 7) - 3
    dy = ((variant + participant_index) % 3) - 1
    if label == 0:  # fist : ovale compact
        axes = (13 + (variant % 2), 15 + (participant_index % 2) + (variant // 2))
        cv2.ellipse(image, (32 + dx, 34 + dy), axes, 0, 0, 360, 255, cv2.FILLED)
    elif label == 1:  # one_finger
        cv2.rectangle(image, (22 + dx, 30 + dy), (44 + dx, 56 + dy), 255, cv2.FILLED)
        cv2.rectangle(image, (29 + dx, 6 + dy), (37 + dx, 36 + dy), 255, cv2.FILLED)
    elif label == 2:  # two_fingers
        cv2.rectangle(image, (16 + dx, 32 + dy), (48 + dx, 56 + dy), 255, cv2.FILLED)
        cv2.rectangle(image, (20 + dx, 8 + dy), (27 + dx, 38 + dy), 255, cv2.FILLED)
        cv2.rectangle(image, (37 + dx, 8 + dy), (44 + dx, 38 + dy), 255, cv2.FILLED)
    elif label == 3:  # open_hand
        cv2.rectangle(image, (16 + dx, 34 + dy), (48 + dx, 56 + dy), 255, cv2.FILLED)
        for x, top in ((10, 18), (20, 10), (30, 6), (40, 10), (48, 18)):
            cv2.rectangle(image, (x + dx, top + dy), (x + 6 + dx, 38 + dy), 255, cv2.FILLED)
    elif label == 4:  # thumbs_up
        cv2.rectangle(image, (22 + dx, 22 + dy), (44 + dx, 56 + dy), 255, cv2.FILLED)
        cv2.rectangle(image, (10 + dx, 6 + dy), (22 + dx, 32 + dy), 255, cv2.FILLED)
    else:
        raise ValueError(f"Label synthétique inconnu : {label}")
    return image


def write_synthetic_dataset(
    root: str | Path,
    *,
    samples_per_class: int = 2,
    participants: Sequence[str] = config.PARTICIPANTS,
    session_cycle: bool = True,
) -> Path:
    """Écrit un mini-dataset synthétique de test (noms sXX_NNNN.png, 64 x 64 binaires)."""
    dataset_root = Path(root)
    for participant_index, participant in enumerate(participants):
        for label, class_name in enumerate(config.CLASSES):
            class_dir = dataset_root / participant / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for sample_index in range(samples_per_class):
                session = f"s{(sample_index % 2) + 1:02d}" if session_cycle else "s01"
                filename = f"{session}_{sample_index + 1:04d}.png"
                silhouette = synthetic_silhouette(label, sample_index, participant_index)
                if not cv2.imwrite(str(class_dir / filename), silhouette):
                    raise RuntimeError(f"Écriture du fixture impossible : {class_dir / filename}")
    return dataset_root


# ---------------------------------------------------------------------------
# Fixtures pytest
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def disable_external_tracking(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isole les tests de Comet ML et Opik : aucun appel réseau accidentel."""
    monkeypatch.setenv("COMET_DISABLED", "true")
    monkeypatch.setenv("OPIK_DISABLED", "true")
    monkeypatch.delenv("COMET_API_KEY", raising=False)
    monkeypatch.delenv("OPIK_API_KEY", raising=False)
    from tracking import opik_tracker

    opik_tracker.reset_tracker()
    yield
    opik_tracker.reset_tracker()


@pytest.fixture
def fake_opik(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Active Opik avec un faux module SDK et retourne ce module de test."""
    from tracking_fakes import build_fake_opik_module

    module = build_fake_opik_module()
    monkeypatch.setitem(sys.modules, "opik", module)
    monkeypatch.setenv("OPIK_API_KEY", "cle-test-locale")
    monkeypatch.setenv("OPIK_DISABLED", "false")
    monkeypatch.setenv("OPIK_PROJECT_NAME", "hand-gesture-recognition-test")
    monkeypatch.setenv("OPIK_WORKSPACE", "workspace-test")

    from tracking import opik_tracker

    opik_tracker.reset_tracker()
    yield module
    opik_tracker.reset_tracker()


@pytest.fixture
def fake_comet(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Installe un faux module Comet ML sans définir de mode (à la charge du test)."""
    from tracking_fakes import build_fake_comet_module

    module = build_fake_comet_module()
    monkeypatch.setitem(sys.modules, "comet_ml", module)
    monkeypatch.setenv("COMET_DISABLED", "false")
    monkeypatch.delenv("COMET_OFFLINE", raising=False)
    monkeypatch.delenv("COMET_OFFLINE_DIRECTORY", raising=False)
    monkeypatch.delenv("COMET_API_KEY", raising=False)
    monkeypatch.delenv("COMET_WORKSPACE", raising=False)
    monkeypatch.setenv("COMET_PROJECT_NAME", "hand-gesture-recognition-test")
    yield module


@pytest.fixture
def empty_roi() -> np.ndarray:
    return make_empty_roi()


@pytest.fixture
def calibrated_background(empty_roi: np.ndarray) -> np.ndarray:
    return preprocessing.calibrate_background(empty_roi)


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    return write_synthetic_dataset(tmp_path / "dataset", samples_per_class=2)
