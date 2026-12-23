"""Petits utilitaires d'interface OpenCV partagés par l'application et la collecte.

OpenCV ne gère pas nativement les accents avec ``cv2.putText`` : les textes
affichés sont donc translittérés en ASCII (les documents et le rapport
conservent, eux, les accents français).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config


@dataclass(frozen=True)
class TextLine:
    """Une ligne de texte stylée pour un panneau d'information OpenCV."""

    text: str
    color: tuple[int, int, int] = (235, 235, 235)
    scale: float = 0.52
    thickness: int = 1
    gap_after: int = 8


def to_ascii(text: str) -> str:
    """Translittère un texte en ASCII pour un affichage fiable avec OpenCV."""
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")


def render_text_panel(
    width: int,
    height: int,
    lines: Sequence[TextLine],
    background: tuple[int, int, int] = (32, 30, 28),
    padding: int = 14,
    border_color: tuple[int, int, int] = (72, 72, 72),
) -> np.ndarray:
    """Dessine un panneau BGR contenant des lignes de texte (ASCII, anti-alias)."""
    if width < 20 or height < 20:
        raise ValueError("Dimensions de panneau trop petites.")
    panel = np.full((height, width, 3), background, dtype=np.uint8)
    if border_color is not None:
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), border_color, 1)

    available = width - 2 * padding
    y = padding
    for line in lines:
        scale = float(line.scale)
        thickness = int(line.thickness)
        raw_text = to_ascii(line.text)
        if not raw_text:
            y += line.gap_after
            continue
        (text_w, text_h), baseline = cv2.getTextSize(raw_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        while text_w > available and scale > 0.30:
            scale -= 0.02
            thickness = max(1, int(line.thickness))
            (text_w, text_h), baseline = cv2.getTextSize(raw_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        line_top = y
        text_baseline = line_top + text_h + baseline
        if text_baseline > height - 4:
            break
        cv2.putText(
            panel,
            raw_text,
            (padding, text_baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            line.color,
            thickness,
            cv2.LINE_AA,
        )
        y = text_baseline + line.gap_after
    return panel


def save_png_unique(image: np.ndarray, prefix: str, directory: Path = config.SCREENSHOTS_DIR) -> Path:
    """Sauvegarde une image réelle (capture) en PNG sous un nom unique.

    Le fichier est nommé ``<prefix>_AAAAMMJJ_HHMMSS_mmm.png`` ; en cas de
    collision, un suffixe numérique est ajouté. Retourne le chemin écrit.
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image à sauvegarder invalide ou vide.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    base_name = f"{prefix}_{stamp}"
    path = directory / f"{base_name}.png"
    suffix = 1
    while path.exists():
        path = directory / f"{base_name}_{suffix}.png"
        suffix += 1
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Écriture de la capture impossible : {path}")
    return path
