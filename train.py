"""Entraînement des quatre modèles classiques et sauvegarde du modèle final.

Protocole strict, sans fuite de données :
    entraînement : participants 01 et 02 uniquement ;
    test réservé : participant 03 (jamais utilisé pour régler un paramètre).

Les quatre configurations sont fixées à l'avance :
    M1 : pixels bruts + k-NN (n_neighbors=5)
    M2 : pixels bruts + SVM (RBF, C=10, gamma='scale')
    M3 : HOG + k-NN (n_neighbors=5)
    M4 : HOG + SVM (RBF, C=10, gamma='scale')  <- modèle final choisi a priori

Chaque modèle est sauvegardé avec ``joblib.dump`` et accompagné d'un fichier
JSON de métadonnées (type de caractéristiques, paramètres HOG, paramètres du
classifieur, classes, date, informations sur le dataset d'entraînement).
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.base import BaseEstimator
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import config
from features import (
    FeatureBundle,
    FeatureError,
    build_feature_matrices,
    compute_dataset_fingerprint,
    discover_samples,
    extract_feature_vector,
    feature_dimension,
    load_feature_matrices,
    save_feature_matrices,
)
from tracking import opik_tracker
from tracking.comet_tracker import log_training_run


def _load_model_trace_metadata(model_path: object, metadata_path: object = None, **kwargs: object) -> dict[str, object]:
    metadata_name = None
    if metadata_path is not None:
        metadata_name = Path(metadata_path).name  # type: ignore[arg-type]
    return {
        "model_file": Path(model_path).name,  # type: ignore[arg-type]
        "metadata_file": metadata_name,
    }


def _load_model_trace_output(result: object, *args: object, **kwargs: object) -> dict[str, object]:
    estimator, metadata = result  # type: ignore[misc]
    return {
        "model_id": metadata.get("model_id"),
        "feature_type": metadata.get("feature_type"),
        "feature_dim": metadata.get("feature_dim"),
        "classifier_type": metadata.get("classifier_type"),
        "classes": metadata.get("classes"),
        "has_predict": hasattr(estimator, "predict"),
    }


def _predict_trace_metadata(
    estimator: object, metadata: Mapping[str, Any], silhouette: object, **kwargs: object
) -> dict[str, object]:
    return {
        "model_id": metadata.get("model_id"),
        "feature_type": metadata.get("feature_type"),
        "classifier_type": metadata.get("classifier_type"),
        "silhouette_shape": list(getattr(silhouette, "shape", ()) or ()),
        "silhouette_dtype": str(getattr(silhouette, "dtype", "")),
        "expected_class": kwargs.get("expected_class"),
    }


def _predict_trace_output(
    result: object, estimator: object, metadata: Mapping[str, Any], silhouette: object, **kwargs: object
) -> dict[str, object]:
    return {
        "predicted_class": result,
        "expected_class": kwargs.get("expected_class"),
        "model_id": metadata.get("model_id"),
        "feature_type": metadata.get("feature_type"),
        "status": "ok",
    }


class TrainingError(RuntimeError):
    """Erreur liée à la séparation des données, à l'entraînement ou au modèle."""


# ---------------------------------------------------------------------------
# Séparation stricte par participant
# ---------------------------------------------------------------------------
def split_by_participant(
    participants: Sequence[str] | np.ndarray,
    y: Sequence[int] | np.ndarray,
    train_participants: Sequence[str] = config.TRAIN_PARTICIPANTS,
    test_participants: Sequence[str] = config.TEST_PARTICIPANTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Retourne les indices d'entraînement et de test par participant.

    Lève ``TrainingError`` si un participant est inconnu du protocole, si les
    ensembles se chevauchent ou si l'un des deux ensembles est vide.
    """
    participant_array = np.asarray(participants).astype(str)
    labels = np.asarray(y)
    if participant_array.ndim != 1 or labels.ndim != 1:
        raise TrainingError("Les participants et les labels doivent être des vecteurs 1D.")
    if participant_array.shape[0] != labels.shape[0] or labels.shape[0] == 0:
        raise TrainingError("Vecteurs participants/labels vides ou de tailles différentes.")

    train_set = {str(name) for name in train_participants}
    test_set = {str(name) for name in test_participants}
    if not train_set or not test_set:
        raise TrainingError("Les ensembles d'entraînement et de test doivent être non vides.")
    if train_set & test_set:
        raise TrainingError(
            f"Fuite de données : participants présents dans entraînement et test : {sorted(train_set & test_set)}."
        )

    present = set(participant_array.tolist())
    unknown = sorted(present - train_set - test_set)
    if unknown:
        raise TrainingError(f"Participants hors protocole (attendus : {sorted(train_set | test_set)}) : {unknown}.")

    train_mask = np.isin(participant_array, sorted(train_set))
    test_mask = np.isin(participant_array, sorted(test_set))
    train_indices = np.flatnonzero(train_mask).astype(np.intp)
    test_indices = np.flatnonzero(test_mask).astype(np.intp)
    if train_indices.size == 0:
        raise TrainingError("Aucune image d'entraînement pour les participants 01 et 02.")
    if test_indices.size == 0:
        raise TrainingError("Aucune image de test pour le participant 03 : la séparation exige sa présence.")
    return train_indices, test_indices


def _validate_class_coverage(y: np.ndarray, indices: np.ndarray, split_name: str) -> None:
    """Vérifie que les cinq classes sont représentées dans un sous-ensemble."""
    expected = set(range(len(config.CLASSES)))
    present = {int(label) for label in np.unique(y[indices]).tolist()}
    missing = sorted(expected - present)
    if missing:
        names = [config.CLASSES[index] if 0 <= index < len(config.CLASSES) else str(index) for index in missing]
        raise TrainingError(
            f"Classes manquantes dans l'ensemble {split_name} : {names}. "
            "Complétez la collecte (50 images par geste et par participant)."
        )
    unexpected = present - expected
    if unexpected:
        raise TrainingError(f"Labels inconnus dans l'ensemble {split_name} : {sorted(unexpected)}.")


# ---------------------------------------------------------------------------
# Construction et entraînement des modèles
# ---------------------------------------------------------------------------
def build_classifier(model_id: str) -> BaseEstimator:
    """Instancie le classifieur non entraîné correspondant à M1, M2, M3 ou M4."""
    if model_id not in config.MODEL_SPECS:
        raise TrainingError(f"Modèle inconnu : {model_id!r} (attendu : M1, M2, M3 ou M4).")
    spec = config.MODEL_SPECS[model_id]
    classifier_type = str(spec["classifier_type"])
    params = copy.deepcopy(dict(spec["classifier_params"]))  # type: ignore[arg-type]
    if classifier_type == "knn":
        return KNeighborsClassifier(**params)
    if classifier_type == "svm":
        return SVC(**params)
    raise TrainingError(f"Type de classifieur inconnu pour {model_id} : {classifier_type!r}.")


def train_model(model_id: str, X_train: np.ndarray, y_train: np.ndarray) -> BaseEstimator:
    """Entraîne un modèle sur les seules données d'entraînement fournies."""
    if model_id not in config.MODEL_SPECS:
        raise TrainingError(f"Modèle inconnu : {model_id!r}.")
    spec = config.MODEL_SPECS[model_id]
    feature_type = str(spec["feature_type"])
    expected_dim = feature_dimension(feature_type)

    features = np.asarray(X_train, dtype=np.float64)
    labels = np.asarray(y_train)
    if features.ndim != 2 or features.shape[1] != expected_dim:
        raise TrainingError(
            f"Dimensions de X_train incompatibles avec {model_id} ({feature_type}) : "
            f"{features.shape}, colonnes attendues = {expected_dim}."
        )
    if labels.ndim != 1 or labels.shape[0] != features.shape[0] or labels.shape[0] == 0:
        raise TrainingError("X_train et y_train ont des tailles incohérentes ou sont vides.")
    if not np.all(np.isfinite(features)):
        raise TrainingError("X_train contient des valeurs non finies (NaN ou infini).")

    _validate_class_coverage(labels, np.arange(labels.shape[0]), "d'entraînement")

    estimator = build_classifier(model_id)
    estimator.fit(features, labels.astype(np.int64, copy=False))
    return estimator


def _feature_params_for(feature_type: str) -> dict[str, Any]:
    if feature_type == "pixels":
        return {"normalization": "pixel / 255.0", "image_size": config.IMAGE_SIZE}
    if feature_type == "hog":
        # Les tuples sont convertis en listes pour que les métadonnées en mémoire
        # soient identiques à celles relues depuis le JSON.
        return {key: list(value) if isinstance(value, tuple) else value for key, value in config.HOG_PARAMS.items()}
    raise TrainingError(f"Type de caractéristiques inconnu : {feature_type!r}.")


def build_model_metadata(
    model_id: str,
    bundle: FeatureBundle,
    train_indices: np.ndarray,
    *,
    train_participants: Sequence[str] = config.TRAIN_PARTICIPANTS,
    test_participants: Sequence[str] = config.TEST_PARTICIPANTS,
) -> dict[str, Any]:
    """Construit les métadonnées complètes à sauvegarder avec un modèle."""
    if model_id not in config.MODEL_SPECS:
        raise TrainingError(f"Modèle inconnu : {model_id!r}.")
    spec = config.MODEL_SPECS[model_id]
    feature_type = str(spec["feature_type"])
    y = np.asarray(bundle.y)
    participants = np.asarray(bundle.participants).astype(str)

    train_labels = y[train_indices]
    training_class_counts = {
        class_name: int(np.count_nonzero(train_labels == class_index))
        for class_index, class_name in enumerate(config.CLASSES)
    }
    total_class_counts = {
        class_name: int(np.count_nonzero(y == class_index)) for class_index, class_name in enumerate(config.CLASSES)
    }
    all_participants = sorted(set(participants.tolist()))
    selected_training = [name for name in train_participants if name in set(participants[train_indices].tolist())]
    metadata: dict[str, Any] = {
        "model_id": model_id,
        "name": str(spec["name"]),
        "is_final_model": model_id == config.FINAL_MODEL_ID,
        "feature_type": feature_type,
        "feature_params": _feature_params_for(feature_type),
        "feature_dim": int(feature_dimension(feature_type)),
        "classifier_type": str(spec["classifier_type"]),
        "classifier_params": copy.deepcopy(dict(spec["classifier_params"])),  # type: ignore[arg-type]
        "classes": list(config.CLASSES),
        "training_date": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_participants": selected_training,
        "split_protocol": {
            "train_participants": list(train_participants),
            "test_participants_reserved": list(test_participants),
            "test_used_for_training_or_tuning": False,
            "final_model_fixed_in_advance": config.FINAL_MODEL_ID,
        },
        "dataset_info": {
            "total_samples": int(y.shape[0]),
            "training_samples": int(train_indices.shape[0]),
            "reserved_test_samples": int(y.shape[0] - train_indices.shape[0]),
            "participants": all_participants,
            "total_class_counts": total_class_counts,
            "training_class_counts": training_class_counts,
        },
        "dataset_fingerprint": bundle.dataset_fingerprint,
        "sklearn_version": sklearn.__version__,
    }
    return metadata


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def train_all_models(
    bundle: FeatureBundle,
    models_dir: str | Path = config.MODELS_DIR,
    *,
    train_participants: Sequence[str] = config.TRAIN_PARTICIPANTS,
    test_participants: Sequence[str] = config.TEST_PARTICIPANTS,
) -> dict[str, dict[str, Any]]:
    """Entraîne M1 à M4 sur les participants 01+02 et sauvegarde modèles et métadonnées.

    M4 est copié vers ``final_model.joblib`` / ``final_model.json`` : ce choix
    est fixé à l'avance, aucune comparaison sur le participant de test n'intervient.
    """
    output_dir = Path(models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y = np.asarray(bundle.y)
    participants = np.asarray(bundle.participants).astype(str)
    if bundle.X_pixels.shape[0] != y.shape[0] or bundle.X_hog.shape[0] != y.shape[0]:
        raise TrainingError("Les matrices X_pixels, X_hog et y n'ont pas le même nombre de lignes.")
    if bundle.participants.shape[0] != y.shape[0]:
        raise TrainingError("Le vecteur participants n'est pas aligné sur y.")

    train_indices, test_indices = split_by_participant(participants, y, train_participants, test_participants)
    _validate_class_coverage(y, train_indices, "d'entraînement")
    _validate_class_coverage(y, test_indices, "de test")

    results: dict[str, dict[str, Any]] = {}
    for model_id in config.MODEL_IDS:
        spec = config.MODEL_SPECS[model_id]
        feature_type = str(spec["feature_type"])
        X_full = bundle.X_pixels if feature_type == "pixels" else bundle.X_hog
        X_train = np.asarray(X_full[train_indices], dtype=np.float64)
        y_train = np.asarray(y[train_indices], dtype=np.int64)

        training_started = time.perf_counter()
        estimator = train_model(model_id, X_train, y_train)
        training_time_s = time.perf_counter() - training_started
        metadata = build_model_metadata(
            model_id,
            bundle,
            train_indices,
            train_participants=train_participants,
            test_participants=test_participants,
        )
        model_path, metadata_path = config.model_paths(model_id, output_dir)
        joblib.dump(estimator, model_path, compress=3)
        _write_json(metadata_path, metadata)

        saved_files = {"model": str(model_path), "metadata": str(metadata_path)}
        if model_id == config.FINAL_MODEL_ID:
            final_model_path, final_metadata_path = config.final_model_paths(output_dir)
            shutil.copy2(model_path, final_model_path)
            _write_json(final_metadata_path, metadata)
            saved_files["final_model"] = str(final_model_path)
            saved_files["final_metadata"] = str(final_metadata_path)

        results[model_id] = {
            "model_path": model_path,
            "metadata_path": metadata_path,
            "metadata": metadata,
            "training_time_s": training_time_s,
            **({"final_model_path": Path(saved_files["final_model"])} if model_id == config.FINAL_MODEL_ID else {}),
        }
    return results


# ---------------------------------------------------------------------------
# Chargement et prédiction (réutilisés par evaluate.py et app.py)
# ---------------------------------------------------------------------------
@opik_tracker.traced(
    "model.load",
    metadata_fn=_load_model_trace_metadata,
    output_fn=_load_model_trace_output,
)
def load_model_with_metadata(
    model_path: str | Path,
    metadata_path: str | Path | None = None,
) -> tuple[BaseEstimator, dict[str, Any]]:
    """Charge un modèle Joblib et ses métadonnées JSON en vérifiant leur cohérence."""
    model_file = Path(model_path)
    metadata_file = Path(metadata_path) if metadata_path is not None else model_file.with_suffix(".json")
    if not model_file.is_file():
        raise TrainingError(f"Modèle introuvable : {model_file}. Exécutez d'abord train.py sur le dataset complet.")
    if not metadata_file.is_file():
        raise TrainingError(f"Métadonnées du modèle introuvables : {metadata_file}")
    try:
        estimator = joblib.load(model_file)
    except Exception as exc:  # joblib peut lever diverses exceptions selon le fichier
        raise TrainingError(f"Chargement du modèle impossible ({model_file}) : {exc}") from exc
    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingError(f"Métadonnées illisibles ({metadata_file}) : {exc}") from exc
    if not isinstance(metadata, dict) or not hasattr(estimator, "predict"):
        raise TrainingError(f"Modèle ou métadonnées invalides : {model_file}")

    classes = metadata.get("classes")
    if classes != list(config.CLASSES):
        raise TrainingError(f"Classes du modèle incompatibles avec config.CLASSES ({metadata_file}).")
    feature_type = metadata.get("feature_type")
    if feature_type not in ("pixels", "hog"):
        raise TrainingError(f"Type de caractéristiques invalide dans {metadata_file}.")
    expected_dim = int(metadata.get("feature_dim", -1))
    if expected_dim != feature_dimension(str(feature_type)):
        raise TrainingError(f"Dimension de caractéristiques incohérente dans {metadata_file} : {expected_dim}.")
    model_dim = getattr(estimator, "n_features_in_", None)
    if model_dim is not None and int(model_dim) != expected_dim:
        raise TrainingError(
            f"Le modèle attend {model_dim} caractéristiques mais les métadonnées en annoncent {expected_dim}."
        )
    estimator_classes = getattr(estimator, "classes_", None)
    if estimator_classes is not None and [int(value) for value in estimator_classes] != list(range(len(classes))):
        raise TrainingError(f"Étiquettes internes du modèle incohérentes ({model_file}).")
    return estimator, metadata


@opik_tracker.traced(
    "prediction",
    metadata_fn=_predict_trace_metadata,
    output_fn=_predict_trace_output,
)
def predict_gesture(
    estimator: BaseEstimator,
    metadata: Mapping[str, Any],
    silhouette: np.ndarray,
    *,
    expected_class: str | None = None,
) -> str:
    """Extrait les caractéristiques puis prédit le geste avec le modèle fourni.

    Cette fonction unique est utilisée par l'évaluation et par l'application
    temps réel afin de garantir exactement la même chaîne inférence.
    ``expected_class`` sert uniquement au traçage optionnel de la classe
    attendue et n'influence jamais la prédiction.
    """
    feature_type = str(metadata["feature_type"])
    classes = list(metadata["classes"])
    features = extract_feature_vector(silhouette, feature_type)
    prediction = estimator.predict(features.reshape(1, -1))[0]
    if isinstance(prediction, (int, np.integer)):
        index = int(prediction)
        if not 0 <= index < len(classes):
            raise TrainingError(f"Prédiction hors classes : {index}.")
        return str(classes[index])
    predicted_label = str(prediction)
    if predicted_label in classes:
        return predicted_label
    raise TrainingError(f"Prédiction inconnue : {prediction!r}.")


# ---------------------------------------------------------------------------
# Cache de caractéristiques vérifié par empreinte du dataset
# ---------------------------------------------------------------------------
def load_or_build_feature_bundle(
    dataset_dir: str | Path = config.DATASET_DIR,
    features_dir: str | Path = config.FEATURES_DIR,
    *,
    rebuild: bool = False,
) -> tuple[FeatureBundle, str]:
    """Recharge les matrices si elles sont à jour, sinon les reconstruit et les sauvegarde.

    Retourne ``(bundle, origine)`` avec ``origine`` valant ``'cache'`` ou
    ``'reconstruit'``. L'empreinte SHA-256 du dataset garantit qu'aucune
    matrice obsolète n'est utilisée.
    """
    records = discover_samples(dataset_dir)
    fingerprint = compute_dataset_fingerprint(records)
    if not rebuild:
        try:
            cached = load_feature_matrices(features_dir)
            if cached.dataset_fingerprint == fingerprint:
                return cached, "cache"
        except FeatureError:
            pass
    bundle = build_feature_matrices(dataset_dir)
    save_feature_matrices(bundle, features_dir)
    return bundle, "reconstruit"


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Entraîne M1 à M4 (pixels/HOG x k-NN/SVM) sur les participants 01 et 02, "
            "sauvegarde le modèle final M4 (HOG + SVM) avec ses métadonnées."
        )
    )
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR, help="Dossier du dataset.")
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=config.FEATURES_DIR,
        help="Dossier des matrices de caractéristiques.",
    )
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR, help="Dossier des modèles sauvegardés.")
    parser.add_argument(
        "--rebuild-features",
        action="store_true",
        help="Reconstruit les matrices même si le cache correspond au dataset.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI de l'entraînement."""
    args = _build_parser().parse_args(argv)
    try:
        bundle, origin = load_or_build_feature_bundle(args.dataset, args.features_dir, rebuild=args.rebuild_features)
        results = train_all_models(bundle, args.models_dir)
    except (TrainingError, FeatureError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    first = results[config.MODEL_IDS[0]]["metadata"]
    dataset_info = first["dataset_info"]
    print(f"Caractéristiques : {origin} ({dataset_info['total_samples']} images).")
    print(
        "Séparation stricte : entraînement = "
        f"{', '.join(config.TRAIN_PARTICIPANTS)} ({dataset_info['training_samples']} images) ; "
        f"test réservé = {', '.join(config.TEST_PARTICIPANTS)} "
        f"({dataset_info['reserved_test_samples']} images, non utilisé)."
    )
    for model_id in config.MODEL_IDS:
        info = results[model_id]
        metadata = info["metadata"]
        counts = metadata["dataset_info"]["training_class_counts"]
        print(
            f"{model_id} - {metadata['name']} : {metadata['dataset_info']['training_samples']} images "
            f"d'entraînement, {metadata['feature_dim']} caractéristiques -> {Path(info['model_path']).name}"
        )
        print("    images/geste (entraînement) : " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    final_meta = results[config.FINAL_MODEL_ID]["metadata"]
    print(
        f"Modèle final (fixé à l'avance, sans validation sur le test) : "
        f"{config.FINAL_MODEL_ID} - {final_meta['name']} -> {Path(args.models_dir) / 'final_model.joblib'}"
    )
    log_training_run(results, feature_origin=origin, models_dir=args.models_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
