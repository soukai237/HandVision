"""Suivi optionnel des entraînements et évaluations avec Comet ML.

Le SDK ``comet_ml`` est importé paresseusement et uniquement lorsqu'un mode
``online`` ou ``offline`` est effectivement configuré. Toute erreur (SDK absent,
clé invalide, réseau indisponible) est interceptée : le pipeline scientifique
continue sans jamais échouer à cause du suivi.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import config
from tracking._utils import sanitize
from tracking.config import CometSettings, get_comet_settings
from tracking.experiment_metadata import environment_metadata, training_parameters

LOGGER = logging.getLogger(__name__)


def _utc_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


class CometTracker:
    """Enveloppe minimale et défensive autour d'une expérience Comet ML."""

    def __init__(self, settings: CometSettings | None = None) -> None:
        self.settings = settings or get_comet_settings()
        self._experiment: Any | None = None
        self._failed = False
        self._error: str | None = None

    @property
    def active(self) -> bool:
        """Vrai si une expérience Comet est ouverte."""
        return self._experiment is not None

    @property
    def error(self) -> str | None:
        """Dernière erreur de suivi rencontrée, sans secret."""
        return self._error

    def start(self, *, name: str | None = None, tags: Sequence[str] | None = None) -> bool:
        """Ouvre une expérience ; retourne ``False`` si le suivi est indisponible."""
        if self._experiment is not None:
            return True
        if self._failed or self.settings.mode == "disabled":
            return False

        try:
            import comet_ml

            config_kwargs: dict[str, Any] = {
                "disabled": False,
                "log_code": False,
                "log_graph": False,
                "parse_args": False,
                "log_git_metadata": False,
                "log_git_patch": False,
                "log_env_details": False,
                "log_env_cpu": False,
                "log_env_gpu": False,
                "log_env_host": False,
                "log_env_network": False,
                "log_env_disk": False,
                "auto_param_logging": False,
                "auto_metric_logging": False,
                "auto_log_co2": False,
                "display_summary_level": 0,
                "tags": list(tags or []),
            }
            if name:
                config_kwargs["name"] = name
            if self.settings.offline_directory:
                config_kwargs["offline_directory"] = self.settings.offline_directory
            experiment_config = comet_ml.ExperimentConfig(**config_kwargs)

            common: dict[str, Any] = {
                "project_name": self.settings.project_name,
                "experiment_config": experiment_config,
            }
            if self.settings.workspace:
                common["workspace"] = self.settings.workspace

            if self.settings.mode == "offline":
                experiment = comet_ml.start(online=False, **common)
            else:
                experiment = comet_ml.start(
                    api_key=self.settings.api_key,
                    online=True,
                    **common,
                )
            self._experiment = experiment
            return True
        except Exception as exc:  # le suivi ne doit jamais bloquer le pipeline
            self._failed = True
            self._error = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Suivi Comet ML indisponible : %s", self._error)
            return False

    def _call(self, method_name: str, *args: Any, **kwargs: Any) -> bool:
        if self._experiment is None:
            return False
        try:
            method = getattr(self._experiment, method_name)
            method(*args, **kwargs)
            return True
        except Exception as exc:  # erreur réseau ou SDK : on continue sans suivi
            self._error = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Journalisation Comet ML ignorée (%s) : %s", method_name, self._error)
            return False

    def log_parameters(self, parameters: Mapping[str, Any], *, prefix: str | None = None) -> bool:
        """Journalise des paramètres (hyperparamètres, environnement)."""
        payload = sanitize(dict(parameters))
        if prefix is None:
            return self._call("log_parameters", payload)
        return self._call("log_parameters", payload, prefix=prefix)

    def log_metrics(
        self,
        metrics: Mapping[str, Any],
        *,
        prefix: str | None = None,
        step: int | None = None,
    ) -> bool:
        """Journalise des métriques numériques."""
        payload = sanitize(dict(metrics))
        kwargs: dict[str, Any] = {}
        if prefix is not None:
            kwargs["prefix"] = prefix
        if step is not None:
            kwargs["step"] = step
        return self._call("log_metrics", payload, **kwargs)

    def log_asset(
        self,
        file_path: str | Path,
        *,
        file_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Téléverse un fichier artefact existant, sans jamais ouvrir un dataset entier."""
        path = Path(file_path)
        if not path.is_file():
            return False
        kwargs: dict[str, Any] = {}
        if file_name is not None:
            kwargs["file_name"] = file_name
        if metadata is not None:
            kwargs["metadata"] = sanitize(dict(metadata))
        return self._call("log_asset", str(path), **kwargs)

    def add_tag(self, tag: str) -> bool:
        """Ajoute une étiquette à l'expérience courante."""
        return self._call("add_tag", str(tag))

    def end(self) -> None:
        """Ferme proprement l'expérience sans masquer les erreurs éventuelles."""
        if self._experiment is None:
            return
        experiment = self._experiment
        self._experiment = None
        try:
            experiment.end()
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Clôture Comet ML ignorée : %s", self._error)

    def __enter__(self) -> CometTracker:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        self.end()
        return False


def _dataset_summary(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    for model_id in config.MODEL_IDS:
        info = results.get(model_id)
        if not info:
            continue
        metadata = info.get("metadata") or {}
        summary: dict[str, Any] = dict(metadata.get("dataset_info") or {})
        summary["dataset_fingerprint"] = metadata.get("dataset_fingerprint")
        return summary
    return {}


def log_training_run(
    results: Mapping[str, Mapping[str, Any]],
    *,
    feature_origin: str,
    models_dir: str | Path,
) -> bool:
    """Enregistre un entraînement complet (paramètres, temps, environnement, artefacts)."""
    settings = get_comet_settings()
    if settings.mode == "disabled":
        return False
    tracker = CometTracker(settings)
    if not tracker.start(name=f"train-{_utc_timestamp()}", tags=["training", config.FINAL_MODEL_ID]):
        return False
    try:
        parameters = training_parameters()
        parameters["run"] = {
            "command": "train",
            "feature_origin": feature_origin,
            "models": list(config.MODEL_IDS),
            "final_model": config.FINAL_MODEL_ID,
        }
        parameters["dataset"] = _dataset_summary(results)
        tracker.log_parameters(parameters)
        tracker.log_parameters({"environment": environment_metadata()})

        for model_id in config.MODEL_IDS:
            info = results.get(model_id)
            if not info:
                continue
            training_time = info.get("training_time_s")
            if training_time is not None:
                tracker.log_metrics({"training_time_s": float(training_time)}, prefix=model_id)
            _, metadata_path = config.model_paths(model_id, Path(models_dir))
            tracker.log_asset(
                metadata_path,
                metadata={"artifact": "model_metadata", "model_id": model_id},
            )

        final_model_path, final_metadata_path = config.final_model_paths(Path(models_dir))
        tracker.log_asset(
            final_metadata_path,
            metadata={"artifact": "final_model_metadata", "model_id": config.FINAL_MODEL_ID},
        )
        tracker.log_asset(
            final_model_path,
            metadata={"artifact": "final_model", "model_id": config.FINAL_MODEL_ID},
        )
        return True
    except Exception as exc:  # ceinture de sécurité supplémentaire
        LOGGER.warning("Suivi Comet ML de l'entraînement ignoré : %s", exc)
        return False
    finally:
        tracker.end()


def _evaluation_artifact_paths(output_dir: Path) -> list[tuple[str, Path]]:
    relative_paths = [
        "metrics/evaluation_metrics.json",
        "metrics/model_comparison.md",
        "metrics/model_comparison.csv",
        "figures/comparison_metrics.png",
        "figures/comparison_inference_time.png",
    ]
    for model_id in config.MODEL_IDS:
        relative_paths.extend(
            [
                f"confusion_matrices/{model_id}_confusion_matrix.csv",
                f"confusion_matrices/confusion_matrix_{model_id}.png",
            ]
        )
    return [(relative, output_dir / relative) for relative in relative_paths]


def log_evaluation_run(artifacts: Any) -> bool:
    """Enregistre une évaluation complète (paramètres, métriques, artefacts utiles)."""
    settings = get_comet_settings()
    if settings.mode == "disabled":
        return False
    tracker = CometTracker(settings)
    if not tracker.start(name=f"evaluate-{_utc_timestamp()}", tags=["evaluation", config.FINAL_MODEL_ID]):
        return False
    try:
        results = artifacts.results
        first_result = results[config.MODEL_IDS[0]]
        parameters = training_parameters()
        parameters["run"] = {
            "command": "evaluate",
            "models": list(config.MODEL_IDS),
            "final_model": config.FINAL_MODEL_ID,
            "test_samples": int(first_result.get("test_samples", 0)),
            "evaluated_classes": list(config.CLASSES),
        }
        parameters["environment"] = environment_metadata()
        tracker.log_parameters(parameters)

        for model_id in config.MODEL_IDS:
            entry = results.get(model_id)
            if not entry:
                continue
            tracker.log_metrics(
                {
                    "accuracy": float(entry["accuracy"]),
                    "macro_precision": float(entry["macro_precision"]),
                    "macro_recall": float(entry["macro_recall"]),
                    "macro_f1": float(entry["macro_f1"]),
                    "mean_inference_time_ms": float(entry["mean_inference_time_ms"]),
                    "total_inference_time_s": float(entry["total_inference_time_s"]),
                },
                prefix=model_id,
            )

        output_dir = Path(artifacts.output_dir)
        for relative, path in _evaluation_artifact_paths(output_dir):
            tracker.log_asset(path, file_name=relative, metadata={"artifact": relative})
        return True
    except Exception as exc:  # ceinture de sécurité supplémentaire
        LOGGER.warning("Suivi Comet ML de l'évaluation ignoré : %s", exc)
        return False
    finally:
        tracker.end()
