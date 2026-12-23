"""Lecture de la configuration de suivi depuis l'environnement et ``.env``.

Variables Comet ML :
    ``COMET_API_KEY``, ``COMET_PROJECT_NAME``, ``COMET_WORKSPACE``,
    ``COMET_DISABLED``, ainsi que les options locales ``COMET_OFFLINE`` et
    ``COMET_OFFLINE_DIRECTORY``.

Variables Opik :
    ``OPIK_API_KEY``, ``OPIK_PROJECT_NAME``, ``OPIK_WORKSPACE``,
    ``OPIK_DISABLED``.

Aucun secret n'est jamais écrit par ce module. Le fichier ``.env`` est ignoré
par Git et n'est chargé que s'il existe.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_PROJECT_NAME = "hand-gesture-recognition"

_DOTENV_LOADED = False


def _ensure_dotenv_loaded() -> None:
    """Charge ``.env`` une seule fois si ``python-dotenv`` est disponible."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    if not ENV_FILE.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    try:
        load_dotenv(ENV_FILE, override=False)
    except OSError:
        return


def parse_bool(value: str | None, *, default: bool = False) -> bool:
    """Interprète une variable d'environnement booléenne de façon tolérante."""
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on", "oui"}:
        return True
    if normalized in {"0", "false", "no", "off", "non"}:
        return False
    return default


def _get_clean(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _resolve_env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    if env is not None:
        return env
    _ensure_dotenv_loaded()
    return os.environ


@dataclass(frozen=True)
class CometSettings:
    """Paramètres résolus pour Comet ML."""

    api_key: str | None = field(default=None, repr=False)
    project_name: str = DEFAULT_PROJECT_NAME
    workspace: str | None = None
    disabled: bool = False
    offline: bool = False
    offline_directory: str | None = None

    @property
    def mode(self) -> str:
        """Mode effectif : ``disabled``, ``offline`` ou ``online``."""
        if self.disabled:
            return "disabled"
        if self.offline:
            return "offline"
        if self.api_key:
            return "online"
        return "disabled"


@dataclass(frozen=True)
class OpikSettings:
    """Paramètres résolus pour Opik."""

    api_key: str | None = field(default=None, repr=False)
    project_name: str = DEFAULT_PROJECT_NAME
    workspace: str | None = None
    disabled: bool = False

    @property
    def enabled(self) -> bool:
        """Vrai uniquement si Opik n'est pas désactivé et qu'une clé existe."""
        return not self.disabled and bool(self.api_key)

    @property
    def mode(self) -> str:
        """Mode effectif : ``online`` ou ``disabled``."""
        return "online" if self.enabled else "disabled"


def get_comet_settings(env: Mapping[str, str] | None = None) -> CometSettings:
    """Construit les paramètres Comet ML à partir de l'environnement fourni."""
    source = _resolve_env(env)
    return CometSettings(
        api_key=_get_clean(source, "COMET_API_KEY"),
        project_name=_get_clean(source, "COMET_PROJECT_NAME") or DEFAULT_PROJECT_NAME,
        workspace=_get_clean(source, "COMET_WORKSPACE"),
        disabled=parse_bool(source.get("COMET_DISABLED"), default=False),
        offline=parse_bool(source.get("COMET_OFFLINE"), default=False),
        offline_directory=_get_clean(source, "COMET_OFFLINE_DIRECTORY"),
    )


def get_opik_settings(env: Mapping[str, str] | None = None) -> OpikSettings:
    """Construit les paramètres Opik à partir de l'environnement fourni."""
    source = _resolve_env(env)
    return OpikSettings(
        api_key=_get_clean(source, "OPIK_API_KEY"),
        project_name=_get_clean(source, "OPIK_PROJECT_NAME") or DEFAULT_PROJECT_NAME,
        workspace=_get_clean(source, "OPIK_WORKSPACE"),
        disabled=parse_bool(source.get("OPIK_DISABLED"), default=False),
    )
