"""Utilitaires internes de sérialisation sûre pour le suivi."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_MAX_DEPTH = 5
_MAX_ITEMS = 50
_MAX_STRING_LENGTH = 500


def sanitize(value: Any, *, _depth: int = 0) -> Any:
    """Convertit une valeur en structure JSON sûre sans jamais journaliser d'image.

    Les tableaux NumPy sont remplacés par leurs métadonnées (forme et type) afin
    qu'aucun pixel brut (image webcam, silhouette, matrice de caractéristiques)
    ne soit envoyé vers un service de suivi.
    """
    if _depth > _MAX_DEPTH:
        return "<profondeur maximale atteinte>"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        if len(value) <= _MAX_STRING_LENGTH:
            return value
        return value[: _MAX_STRING_LENGTH - 3] + "..."
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return sanitize(value.item(), _depth=_depth)
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (bytes, bytearray)):
        return f"<{type(value).__name__}: {len(value)} octets>"
    if isinstance(value, Mapping):
        items = list(value.items())[:_MAX_ITEMS]
        return {str(key): sanitize(item, _depth=_depth + 1) for key, item in items}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)[:_MAX_ITEMS]
        return [sanitize(item, _depth=_depth + 1) for item in items]
    return sanitize(str(value), _depth=_depth + 1)
