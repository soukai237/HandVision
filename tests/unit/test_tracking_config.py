"""Tests unitaires de la configuration de suivi (variables d'environnement)."""

from __future__ import annotations

import pytest

from tracking.config import (
    DEFAULT_PROJECT_NAME,
    get_comet_settings,
    get_opik_settings,
    parse_bool,
)

pytestmark = pytest.mark.unit


def test_comet_defaults_are_disabled_without_api_key():
    settings = get_comet_settings(env={})
    assert settings.mode == "disabled"
    assert settings.project_name == DEFAULT_PROJECT_NAME == "hand-gesture-recognition"
    assert settings.api_key is None and settings.workspace is None


def test_comet_online_offline_and_disabled_modes():
    online = get_comet_settings(
        env={
            "COMET_API_KEY": "cle-comet-test",
            "COMET_WORKSPACE": "espace-test",
            "COMET_PROJECT_NAME": "projet-test",
        }
    )
    assert online.mode == "online"
    assert online.project_name == "projet-test"
    assert online.workspace == "espace-test"
    assert "cle-comet-test" not in repr(online)

    offline = get_comet_settings(
        env={
            "COMET_OFFLINE": "true",
            "COMET_OFFLINE_DIRECTORY": "runs-locales",
            "COMET_PROJECT_NAME": "  ",
        }
    )
    assert offline.mode == "offline"
    assert offline.offline_directory == "runs-locales"
    assert offline.project_name == DEFAULT_PROJECT_NAME

    disabled = get_comet_settings(env={"COMET_API_KEY": "cle", "COMET_OFFLINE": "true", "COMET_DISABLED": "true"})
    assert disabled.mode == "disabled"


def test_opik_requires_key_and_is_disabled_by_flag_or_absence():
    assert get_opik_settings(env={}).mode == "disabled"
    enabled = get_opik_settings(
        env={
            "OPIK_API_KEY": "cle-opik-test",
            "OPIK_WORKSPACE": "espace-test",
            "OPIK_PROJECT_NAME": "projet-test",
        }
    )
    assert enabled.enabled and enabled.mode == "online"
    assert enabled.project_name == "projet-test"
    assert enabled.workspace == "espace-test"
    assert "cle-opik-test" not in repr(enabled)

    disabled = get_opik_settings(env={"OPIK_API_KEY": "cle", "OPIK_DISABLED": "1"})
    assert not disabled.enabled and disabled.mode == "disabled"
    assert get_opik_settings(env={"OPIK_API_KEY": "  "}).mode == "disabled"


def test_parse_bool_accepts_common_values_and_defaults():
    for value in ("1", "true", "TRUE", "yes", "on", "oui"):
        assert parse_bool(value) is True
    for value in ("0", "false", "NO", "off", "non"):
        assert parse_bool(value, default=True) is False
    assert parse_bool(None, default=True) is True
    assert parse_bool("valeur-inconnue", default=False) is False


def test_settings_are_read_from_os_environ_when_env_not_given(monkeypatch):
    monkeypatch.setenv("COMET_DISABLED", "false")
    monkeypatch.setenv("COMET_API_KEY", "cle-os")
    monkeypatch.setenv("COMET_PROJECT_NAME", "projet-os")
    monkeypatch.setenv("OPIK_DISABLED", "false")
    monkeypatch.setenv("OPIK_API_KEY", "cle-opik-os")
    monkeypatch.setenv("OPIK_PROJECT_NAME", "opik-os")

    comet = get_comet_settings()
    opik = get_opik_settings()
    assert comet.mode == "online" and comet.project_name == "projet-os"
    assert opik.enabled and opik.project_name == "opik-os"
