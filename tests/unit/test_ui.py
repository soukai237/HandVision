"""Tests unitaires de ui.py (translittération ASCII, panneaux, captures PNG uniques)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ui import TextLine, render_text_panel, save_png_unique, to_ascii


def test_to_ascii_transliterates_french_accents_and_symbols():
    assert to_ascii("Sélectionner") == "Selectionner"
    assert to_ascii("Valider àéèêçù") == "Valider aeeecu"
    assert to_ascii("Aucune main — prête") == "Aucune main  prete"
    assert to_ascii("Pause") == "Pause"
    assert to_ascii("") == ""


def test_render_text_panel_dimensions_colors_and_validation():
    lines = [
        TextLine("ETAT DU SYSTEME", (230, 210, 60), 0.52, 1, 6),
        TextLine("Aucune main", (60, 220, 240), 0.8, 2, 8),
    ]
    panel = render_text_panel(640, 180, lines, background=(28, 28, 30), padding=12)

    assert panel.shape == (180, 640, 3) and panel.dtype == np.uint8
    background = np.array([28, 28, 30], dtype=np.uint8)
    # le fond est majoritaire mais du texte a bien été dessiné
    assert np.count_nonzero(np.all(panel == background, axis=2)) < panel.shape[0] * panel.shape[1]
    assert np.count_nonzero(np.any(panel != background, axis=2)) > 100
    # bordure 1 pixel présente
    assert tuple(int(v) for v in panel[0, 0]) == (72, 72, 72)

    with pytest.raises(ValueError):
        render_text_panel(10, 100, lines)
    with pytest.raises(ValueError):
        render_text_panel(100, 19, lines)


def test_render_text_panel_handles_long_lines_and_overflow_safely():
    long_line = TextLine("X" * 400, (235, 235, 235), 0.6, 1, 4)
    panel = render_text_panel(300, 60, [long_line])
    assert panel.shape == (60, 300, 3)
    background = np.array([32, 30, 28], dtype=np.uint8)
    assert np.count_nonzero(np.any(panel != background, axis=2)) > 50

    # beaucoup de lignes : le rendu s'arrête proprement avant de déborder
    many = [TextLine(f"Ligne {index}") for index in range(40)]
    crowded = render_text_panel(320, 100, many)
    assert crowded.shape == (100, 320, 3)
    empty = render_text_panel(320, 100, [])
    assert empty.shape == (100, 320, 3) and empty.dtype == np.uint8


def test_save_png_unique_writes_distinct_readable_files(tmp_path):
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    image[:, :, 1] = 200

    first = save_png_unique(image, "app", tmp_path / "captures")
    second = save_png_unique(image, "app", tmp_path / "captures")

    assert first != second
    assert first.parent == tmp_path / "captures"
    assert first.name.startswith("app_") and first.suffix == ".png"
    for path in (first, second):
        assert path.is_file() and path.stat().st_size > 0
        loaded = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert loaded is not None and np.array_equal(loaded, image)

    with pytest.raises(ValueError):
        save_png_unique(np.zeros((0, 0, 3), dtype=np.uint8), "app", tmp_path / "captures")
    with pytest.raises(ValueError):
        save_png_unique("pas une image", "app", tmp_path / "captures")  # type: ignore[arg-type]
    # aucun fichier écrit par les appels invalides
    assert len(list((tmp_path / "captures").glob("*.png"))) == 2


pytestmark = pytest.mark.unit
