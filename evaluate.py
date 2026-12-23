"""Évaluation comparative des quatre modèles sur le participant de test réservé.

Pour M1 à M4, sur exactement le même ensemble de test (participant_03) :
* accuracy, précision macro, rappel macro, F1-score macro ;
* temps moyen d'inférence par image, extraction des caractéristiques ET
  prédiction incluses (mêmes conditions : images chargées, un appel de
  préchauffage non chronométré par modèle, même ordre) ;
* matrices de confusion (figure PNG + CSV), rapports de classification ;
* tableau comparatif (CSV + Markdown + JSON), graphiques comparatifs ;
* exemples de silhouettes mal classées et résumé d'analyse factuel.

Toutes les valeurs enregistrées sont calculées à partir des modèles réellement
entraînés et des images réelles du dataset ; aucun résultat n'est simulé.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config  # noqa: E402
from features import (  # noqa: E402
    FeatureError,
    discover_samples,
    load_silhouette,
)
from tracking import opik_tracker  # noqa: E402
from tracking.comet_tracker import log_evaluation_run  # noqa: E402
from train import TrainingError, load_model_with_metadata, predict_gesture  # noqa: E402


def _evaluate_single_model_trace_metadata(
    model_id: str,
    estimator: object,
    metadata: Mapping[str, Any],
    silhouettes: Sequence[object],
    y_true: Any,
    classes: Sequence[str],
    relative_paths: Sequence[str],
    **kwargs: object,
) -> dict[str, object]:
    class_names = list(classes)
    expected: list[str] = []
    for index in list(y_true)[:]:
        integer = int(index)
        if 0 <= integer < len(class_names):
            expected.append(class_names[integer])
    return {
        "model_id": model_id,
        "feature_type": metadata.get("feature_type"),
        "feature_dim": metadata.get("feature_dim"),
        "classifier_type": metadata.get("classifier_type"),
        "classifier_params": metadata.get("classifier_params"),
        "test_samples": len(silhouettes),
        "classes": class_names,
        "expected_classes": sorted(set(expected)),
    }


def _evaluate_single_model_trace_output(
    result: Mapping[str, Any], *args: object, **kwargs: object
) -> dict[str, object]:
    return {
        "model_id": result.get("model_id"),
        "accuracy": result.get("accuracy"),
        "macro_precision": result.get("macro_precision"),
        "macro_recall": result.get("macro_recall"),
        "macro_f1": result.get("macro_f1"),
        "mean_inference_time_ms": result.get("mean_inference_time_ms"),
        "misclassified_count": len(result.get("misclassified", [])),
        "misclassified_preview": [
            {"expected": error.get("true"), "predicted": error.get("predicted")}
            for error in list(result.get("misclassified", []))[:5]
        ],
        "top_confusions": list(result.get("top_confusions", []))[:5],
    }


def _evaluate_models_trace_metadata(*args: object, **kwargs: object) -> dict[str, object]:
    models_dir = kwargs.get("models_dir", config.MODELS_DIR)
    dataset_dir = kwargs.get("dataset_dir", config.DATASET_DIR)
    output_dir = kwargs.get("output_dir", config.RESULTS_DIR)
    test_participants = kwargs.get("test_participants", config.TEST_PARTICIPANTS)
    classes = kwargs.get("classes", config.CLASSES)
    return {
        "models": list(config.MODEL_IDS),
        "final_model": config.FINAL_MODEL_ID,
        "models_dir": Path(models_dir).name,  # type: ignore[arg-type]
        "dataset_dir": Path(dataset_dir).name,  # type: ignore[arg-type]
        "output_dir": Path(output_dir).name,  # type: ignore[arg-type]
        "test_participants": list(test_participants),  # type: ignore[arg-type]
        "classes": list(classes),  # type: ignore[arg-type]
    }


def _evaluate_models_trace_output(result: object, *args: object, **kwargs: object) -> dict[str, object]:
    results = result.results  # type: ignore[attr-defined]
    return {
        "written_files": len(result.written_files),  # type: ignore[attr-defined]
        "models": {
            model_id: {
                "accuracy": entry["accuracy"],
                "macro_f1": entry["macro_f1"],
            }
            for model_id, entry in results.items()
        },
    }


class EvaluationError(RuntimeError):
    """Erreur de protocole ou de données pendant l'évaluation."""


@dataclass
class EvaluationArtifacts:
    """Résultats et fichiers produits par l'évaluation."""

    results: dict[str, dict[str, Any]]
    output_dir: Path
    written_files: list[Path]
    summary_markdown: str


# ---------------------------------------------------------------------------
# Évaluation d'un modèle
# ---------------------------------------------------------------------------
def _validate_model_metadata(model_id: str, metadata: dict[str, Any], test_participants: set[str]) -> None:
    if metadata.get("model_id") != model_id:
        raise EvaluationError(f"Métadonnées incohérentes pour {model_id} : model_id = {metadata.get('model_id')!r}.")
    spec = config.MODEL_SPECS[model_id]
    if metadata.get("feature_type") != spec["feature_type"]:
        raise EvaluationError(
            f"Type de caractéristiques incohérent pour {model_id} : "
            f"{metadata.get('feature_type')!r} au lieu de {spec['feature_type']!r}."
        )
    if metadata.get("classifier_type") != spec["classifier_type"]:
        raise EvaluationError(f"Classifieur incohérent pour {model_id} : {metadata.get('classifier_type')!r}.")
    training_participants = {str(name) for name in metadata.get("training_participants", [])}
    if not training_participants:
        raise EvaluationError(f"Participants d'entraînement absents des métadonnées de {model_id}.")
    leakage = training_participants & test_participants
    if leakage:
        raise EvaluationError(
            f"Fuite de données détectée pour {model_id} : participants de test utilisés à "
            f"l'entraînement : {sorted(leakage)}."
        )
    protocol = metadata.get("split_protocol", {})
    if protocol.get("test_used_for_training_or_tuning") is not False:
        raise EvaluationError(
            f"Protocole invalide pour {model_id} : le test ne doit pas servir à l'entraînement ou au réglage."
        )


@opik_tracker.traced(
    "evaluation.model",
    metadata_fn=_evaluate_single_model_trace_metadata,
    output_fn=_evaluate_single_model_trace_output,
)
def _evaluate_single_model(
    model_id: str,
    estimator: Any,
    metadata: dict[str, Any],
    silhouettes: Sequence[np.ndarray],
    y_true: np.ndarray,
    classes: Sequence[str],
    relative_paths: Sequence[str],
) -> dict[str, Any]:
    """Calcule métriques, temps d'inférence et erreurs pour un modèle."""
    class_list = list(classes)
    class_to_index = {name: index for index, name in enumerate(class_list)}
    labels = list(range(len(class_list)))
    sample_count = len(silhouettes)

    # Les prédictions unitaires sont regroupées dans le trace global d'évaluation
    # afin de ne pas fausser le temps d'inférence mesuré ni saturer Opik.
    with opik_tracker.suppress_sync():
        # Préchargement unique : un appel non chronométré pour stabiliser les caches.
        _ = predict_gesture(estimator, metadata, silhouettes[0])

        y_pred = np.zeros(sample_count, dtype=np.int64)
        elapsed_seconds = np.zeros(sample_count, dtype=np.float64)
        for index, silhouette in enumerate(silhouettes):
            start = time.perf_counter()
            predicted_name = predict_gesture(estimator, metadata, silhouette)
            elapsed_seconds[index] = time.perf_counter() - start
            if predicted_name not in class_to_index:
                raise EvaluationError(f"{model_id} a prédit une classe inconnue : {predicted_name!r}.")
            y_pred[index] = class_to_index[predicted_name]

    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_list,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_list,
        digits=4,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    total_time = float(elapsed_seconds.sum())
    mean_time_ms = float(total_time / sample_count * 1000.0)

    per_class_metrics = []
    for class_name in class_list:
        class_stats = report_dict[class_name]
        per_class_metrics.append(
            {
                "class": class_name,
                "precision": float(class_stats["precision"]),
                "recall": float(class_stats["recall"]),
                "f1_score": float(class_stats["f1-score"]),
                "support": int(round(float(class_stats["support"]))),
            }
        )

    misclassified: list[dict[str, Any]] = []
    for index in np.flatnonzero(y_pred != y_true):
        misclassified.append(
            {
                "sample_index": int(index),
                "image": relative_paths[int(index)],
                "true": class_list[int(y_true[index])],
                "predicted": class_list[int(y_pred[index])],
            }
        )

    top_confusions = []
    for true_index, true_name in enumerate(class_list):
        for predicted_index, predicted_name in enumerate(class_list):
            if true_index == predicted_index:
                continue
            count = int(matrix[true_index, predicted_index])
            if count > 0:
                top_confusions.append({"true": true_name, "predicted": predicted_name, "count": count})
    top_confusions.sort(key=lambda item: (-item["count"], item["true"], item["predicted"]))

    return {
        "model_id": model_id,
        "name": str(metadata.get("name", model_id)),
        "feature_type": str(metadata["feature_type"]),
        "feature_dim": int(metadata["feature_dim"]),
        "classifier_type": str(metadata["classifier_type"]),
        "classifier_params": dict(metadata.get("classifier_params", {})),
        "accuracy": accuracy,
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "mean_inference_time_ms": mean_time_ms,
        "total_inference_time_s": total_time,
        "test_samples": int(sample_count),
        "confusion_matrix": matrix,
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "per_class_metrics": per_class_metrics,
        "misclassified": misclassified,
        "top_confusions": top_confusions,
        "y_pred": y_pred,
    }


def _serializable_metrics(entry: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "model_id": entry["model_id"],
        "name": entry["name"],
        "feature_type": entry["feature_type"],
        "feature_dim": entry["feature_dim"],
        "classifier_type": entry["classifier_type"],
        "classifier_params": entry["classifier_params"],
        "accuracy": entry["accuracy"],
        "macro_precision": entry["macro_precision"],
        "macro_recall": entry["macro_recall"],
        "macro_f1": entry["macro_f1"],
        "mean_inference_time_ms": entry["mean_inference_time_ms"],
        "total_inference_time_s": entry["total_inference_time_s"],
        "test_samples": entry["test_samples"],
        "confusion_matrix": np.asarray(entry["confusion_matrix"]).tolist(),
        "classification_report": entry["classification_report_dict"],
        "classification_report_text": entry["classification_report_text"],
        "per_class_metrics": entry["per_class_metrics"],
        "misclassified_count": len(entry["misclassified"]),
        "top_confusions": entry["top_confusions"],
    }
    return payload


# ---------------------------------------------------------------------------
# Tableau comparatif
# ---------------------------------------------------------------------------
def _representation_label(feature_type: str) -> str:
    return "Pixels bruts (4096)" if feature_type == "pixels" else "HOG (1764)"


def _classifier_label(classifier_type: str) -> str:
    return "k-NN (k=5)" if classifier_type == "knn" else "SVM RBF (C=10, gamma='scale')"


def _short_label(model_id: str) -> str:
    spec = config.MODEL_SPECS[model_id]
    representation = "Pixels" if spec["feature_type"] == "pixels" else "HOG"
    classifier = "k-NN" if spec["classifier_type"] == "knn" else "SVM"
    return f"{representation}+{classifier}"


def build_comparison_rows(results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Construit les lignes du tableau comparatif dans l'ordre M1..M4."""
    rows: list[dict[str, Any]] = []
    for model_id in config.MODEL_IDS:
        entry = results[model_id]
        rows.append(
            {
                "model_id": model_id,
                "modele": entry["name"],
                "representation": _representation_label(entry["feature_type"]),
                "classificateur": _classifier_label(entry["classifier_type"]),
                "accuracy": entry["accuracy"],
                "precision_macro": entry["macro_precision"],
                "rappel_macro": entry["macro_recall"],
                "f1_macro": entry["macro_f1"],
                "temps_moyen_ms": entry["mean_inference_time_ms"],
                "echantillons_test": entry["test_samples"],
            }
        )
    return rows


def build_comparison_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """Tableau Markdown comparatif des quatre modèles."""
    header = (
        "| Modèle | Représentation | Classificateur | Accuracy | Précision macro | "
        "Rappel macro | F1 macro | Temps moyen (ms/image) |\n"
        "|---|---|---|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for row in rows:
        model_label = f"{row['model_id']} (final)" if row["model_id"] == config.FINAL_MODEL_ID else row["model_id"]
        lines.append(
            f"| {model_label} | {row['representation']} | {row['classificateur']} | "
            f"{row['accuracy']:.4f} | {row['precision_macro']:.4f} | {row['rappel_macro']:.4f} | "
            f"{row['f1_macro']:.4f} | {row['temps_moyen_ms']:.4f} |"
        )
    return "\n".join(lines)


def _write_comparison_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "model_id",
        "modele",
        "representation",
        "classificateur",
        "accuracy",
        "precision_macro",
        "rappel_macro",
        "f1_macro",
        "temps_moyen_ms",
        "echantillons_test",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "accuracy": f"{row['accuracy']:.6f}",
                    "precision_macro": f"{row['precision_macro']:.6f}",
                    "rappel_macro": f"{row['rappel_macro']:.6f}",
                    "f1_macro": f"{row['f1_macro']:.6f}",
                    "temps_moyen_ms": f"{row['temps_moyen_ms']:.6f}",
                }
            )


# ---------------------------------------------------------------------------
# Figures : matrices de confusion, graphiques, erreurs
# ---------------------------------------------------------------------------
def save_confusion_matrix_figure(
    matrix: np.ndarray,
    classes: Sequence[str],
    model_id: str,
    model_name: str,
    output_path: Path,
) -> Path:
    """Trace et sauvegarde la matrice de confusion (effectifs)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(7.0, 5.8))
    image = axis.imshow(values, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    tick_positions = np.arange(len(classes))
    axis.set_xticks(tick_positions, labels=list(classes), rotation=20, ha="right")
    axis.set_yticks(tick_positions, labels=list(classes))
    axis.set_xlabel("Geste prédit")
    axis.set_ylabel("Geste réel")
    axis.set_title(f"Matrice de confusion - {model_id} ({model_name})")
    threshold = values.max() / 2.0 if values.size and values.max() > 0 else 0.5
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = int(values[row, col])
            color = "white" if values[row, col] > threshold else "black"
            axis.text(col, row, str(value), ha="center", va="center", color=color, fontsize=10)
    figure.tight_layout()
    try:
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return output_path


def _write_confusion_csv(matrix: np.ndarray, classes: Sequence[str], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["vrai\\predit", *classes])
        for true_index, class_name in enumerate(classes):
            writer.writerow([class_name, *[int(value) for value in matrix[true_index]]])


def _model_axis_labels() -> list[str]:
    return [f"{model_id}\n{_short_label(model_id)}" for model_id in config.MODEL_IDS]


def save_comparison_metrics_chart(
    results: dict[str, dict[str, Any]],
    test_participants: Sequence[str],
    output_path: Path,
) -> Path:
    """Graphique en barres groupées des quatre métriques pour M1..M4."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    metric_labels = ["Accuracy", "Précision macro", "Rappel macro", "F1 macro"]
    colors = ["#2f6fb0", "#e08a1e", "#3a9d5d", "#9b59b6"]
    model_ids = list(config.MODEL_IDS)
    x = np.arange(len(model_ids))
    width = 0.2
    figure, axis = plt.subplots(figsize=(10.0, 5.6))
    for offset, (key, label, color) in enumerate(zip(metric_keys, metric_labels, colors, strict=True)):
        values = [results[model_id][key] for model_id in model_ids]
        positions = x + (offset - 1.5) * width
        bars = axis.bar(positions, values, width=width, label=label, color=color)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(1.04, bar.get_height() + 0.015),
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axis.set_xticks(x, labels=_model_axis_labels())
    axis.set_ylim(0.0, 1.12)
    axis.set_ylabel("Score")
    axis.set_title("Comparaison des modèles sur le participant de test (" + ", ".join(test_participants) + ")")
    axis.grid(axis="y", alpha=0.3)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", ncol=4, frameon=False)
    figure.tight_layout()
    try:
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return output_path


def save_inference_time_chart(
    results: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Graphique du temps moyen d'inférence par image (extraction + prédiction)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_ids = list(config.MODEL_IDS)
    values = [results[model_id]["mean_inference_time_ms"] for model_id in model_ids]
    figure, axis = plt.subplots(figsize=(8.8, 5.0))
    bars = axis.bar(np.arange(len(model_ids)), values, color=["#2f6fb0", "#2f6fb0", "#3a9d5d", "#3a9d5d"])
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values) * 0.02 if max(values) > 0 else 0.02,
            f"{value:.4f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axis.set_xticks(np.arange(len(model_ids)), labels=_model_axis_labels())
    axis.set_ylim(0.0, max(values) * 1.22 if max(values) > 0 else 1.0)
    axis.set_ylabel("Temps moyen (ms / image)")
    axis.set_title("Temps moyen d'inférence par image (extraction + prédiction)")
    axis.grid(axis="y", alpha=0.3)
    axis.set_axisbelow(True)
    figure.tight_layout()
    try:
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return output_path


def _select_error_examples(misclassified: Sequence[dict[str, Any]], max_examples: int) -> list[dict[str, Any]]:
    """Sélectionne au plus ``max_examples`` erreurs en variant les paires (vrai, prédit)."""
    if max_examples <= 0 or not misclassified:
        return []
    groups: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()
    for error in sorted(misclassified, key=lambda item: (item["true"], item["predicted"], item["image"])):
        groups.setdefault((error["true"], error["predicted"]), []).append(error)
    selected: list[dict[str, Any]] = []
    while len(selected) < max_examples and groups:
        for key in list(groups.keys()):
            selected.append(groups[key].pop(0))
            if not groups[key]:
                del groups[key]
            if len(selected) >= max_examples:
                break
    return selected


def save_misclassified_examples(
    silhouettes: Sequence[np.ndarray],
    misclassified: Sequence[dict[str, Any]],
    classes: Sequence[str],
    model_id: str,
    model_name: str,
    output_path: Path,
    max_examples: int = 8,
) -> Path:
    """Planche des silhouettes mal classées (vrai geste / geste prédit)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = _select_error_examples(misclassified, max_examples)
    if not selected:
        figure, axis = plt.subplots(figsize=(8.0, 2.6))
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            f"Aucune erreur de classification pour {model_id} ({model_name})\nsur le participant de test.",
            ha="center",
            va="center",
            fontsize=12,
        )
        figure.tight_layout()
        try:
            figure.savefig(output_path, dpi=150, bbox_inches="tight")
        finally:
            plt.close(figure)
        return output_path

    columns = min(4, len(selected))
    rows = (len(selected) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.25 * rows), squeeze=False)
    for index, axis in enumerate(axes.flat):
        if index >= len(selected):
            axis.axis("off")
            continue
        error = selected[index]
        silhouette = silhouettes[int(error["sample_index"])]
        axis.imshow(silhouette, cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"Vrai : {error['true']}\nPrédit : {error['predicted']}", fontsize=10, color="#a61b1b")
        axis.set_xlabel(Path(error["image"]).name, fontsize=7)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(f"Exemples mal classés - {model_id} ({model_name})", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    try:
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return output_path


# ---------------------------------------------------------------------------
# Résumé Markdown (analyse factuelle générée à partir des résultats réels)
# ---------------------------------------------------------------------------
def _build_evaluation_summary(
    results: dict[str, dict[str, Any]],
    comparison_markdown: str,
    *,
    test_participants: Sequence[str],
    test_samples: int,
    generated_at: str,
) -> str:
    lines: list[str] = [
        "# Résumé de l'évaluation comparative",
        "",
        f"- Date de génération (UTC) : {generated_at}",
        f"- Participants de test (jamais utilisés à l'entraînement) : {', '.join(test_participants)}",
        f"- Nombre d'images de test : {test_samples}",
        f"- Modèle final fixé à l'avance : {config.FINAL_MODEL_ID} "
        f"({config.MODEL_SPECS[config.FINAL_MODEL_ID]['name']})",
        "- Portée du temps mesuré : extraction des caractéristiques + prédiction "
        "(images déjà chargées, un appel de préchauffage non chronométré par modèle).",
        "",
        "## Tableau comparatif",
        "",
        comparison_markdown,
        "",
        "## Analyse automatique des écarts",
        "",
    ]

    def delta_line(
        title: str,
        reference_id: str,
        comparison_id: str,
    ) -> str:
        reference = results[reference_id]
        comparison = results[comparison_id]
        delta_accuracy = comparison["accuracy"] - reference["accuracy"]
        delta_f1 = comparison["macro_f1"] - reference["macro_f1"]
        delta_time = comparison["mean_inference_time_ms"] - reference["mean_inference_time_ms"]
        if reference["mean_inference_time_ms"] > 0:
            time_ratio = comparison["mean_inference_time_ms"] / reference["mean_inference_time_ms"]
            time_text = f"{delta_time:+.4f} ms ({time_ratio:.2f} x)"
        else:
            time_text = f"{delta_time:+.4f} ms"
        return (
            f"- {title} ({comparison_id} - {reference_id}) : accuracy {delta_accuracy:+.4f} pt, "
            f"F1 macro {delta_f1:+.4f} pt, temps {time_text}."
        )

    lines.append("### Effet de la représentation (pixels bruts vs HOG)")
    lines.append(delta_line("Avec k-NN : HOG - pixels", "M1", "M3"))
    lines.append(delta_line("Avec SVM : HOG - pixels", "M2", "M4"))
    lines.append("")
    lines.append("### Effet du classifieur (k-NN vs SVM)")
    lines.append(delta_line("Sur pixels bruts : SVM - k-NN", "M1", "M2"))
    lines.append(delta_line("Sur HOG : SVM - k-NN", "M3", "M4"))
    lines.append("")

    best_accuracy_id = max(config.MODEL_IDS, key=lambda model_id: results[model_id]["accuracy"])
    best_f1_id = max(config.MODEL_IDS, key=lambda model_id: results[model_id]["macro_f1"])
    fastest_id = min(config.MODEL_IDS, key=lambda model_id: results[model_id]["mean_inference_time_ms"])
    lines.append("### Meilleures valeurs observées")
    lines.append(f"- Accuracy la plus élevée : {best_accuracy_id} ({results[best_accuracy_id]['accuracy']:.4f}).")
    lines.append(f"- F1 macro le plus élevé : {best_f1_id} ({results[best_f1_id]['macro_f1']:.4f}).")
    lines.append(
        f"- Temps moyen le plus faible : {fastest_id} ({results[fastest_id]['mean_inference_time_ms']:.4f} ms/image)."
    )
    lines.append("")
    lines.append("### Principales confusions et erreurs")
    for model_id in config.MODEL_IDS:
        entry = results[model_id]
        lines.append(f"#### {model_id} - {entry['name']}")
        confusions = entry["top_confusions"]
        if confusions:
            confusion_text = ", ".join(
                f"{item['true']} -> {item['predicted']} ({item['count']})" for item in confusions[:5]
            )
            lines.append(f"- Confusions (vrai -> prédit, effectif) : {confusion_text}.")
        else:
            lines.append("- Aucune confusion sur l'ensemble de test.")
        errors = entry["misclassified"]
        lines.append(
            f"- Erreurs : {len(errors)} / {entry['test_samples']} images (accuracy = {entry['accuracy']:.4f})."
        )
        for error in errors[:5]:
            lines.append(f"  - `{error['image']}` : vrai = {error['true']}, prédit = {error['predicted']}.")
        if len(errors) > 5:
            lines.append(f"  - ... et {len(errors) - 5} autre(s) erreur(s) dans `{model_id}_misclassified.json`.")
        lines.append("")

    lines.extend(
        [
            "## Interprétation qualitative (à compléter à partir des figures réelles)",
            "",
            "Les paragraphes d'interprétation doivent s'appuyer sur les erreurs réelles ci-dessus, "
            "les matrices de confusion (`results/confusion_matrices/`) et les planches de silhouettes "
            "mal classées (`results/figures/misclassified_*.png`). Les causes avancées doivent être "
            "vérifiées visuellement sur ces images ; aucun résultat n'est simulé.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration complète
# ---------------------------------------------------------------------------
@opik_tracker.traced(
    "evaluation.evaluate_models",
    metadata_fn=_evaluate_models_trace_metadata,
    output_fn=_evaluate_models_trace_output,
)
def evaluate_models(
    *,
    models_dir: str | Path = config.MODELS_DIR,
    dataset_dir: str | Path = config.DATASET_DIR,
    output_dir: str | Path = config.RESULTS_DIR,
    test_participants: Sequence[str] = config.TEST_PARTICIPANTS,
    classes: Sequence[str] = config.CLASSES,
) -> EvaluationArtifacts:
    """Évalue M1 à M4 sur le participant de test et écrit tous les livrables."""
    class_list = list(classes)
    if class_list != list(config.CLASSES):
        raise EvaluationError("Les classes d'évaluation doivent correspondre exactement à config.CLASSES.")
    test_set = {str(name) for name in test_participants}
    if not test_set:
        raise EvaluationError("Aucun participant de test fourni.")
    if test_set & set(config.TRAIN_PARTICIPANTS):
        raise EvaluationError("Le participant de test ne peut pas appartenir aux participants d'entraînement.")

    models_path = Path(models_dir)
    output_path = Path(output_dir)
    metrics_dir = output_path / "metrics"
    confusion_dir = output_path / "confusion_matrices"
    figures_dir = output_path / "figures"

    # 1) Chargement et vérification des quatre modèles + du modèle final.
    loaded_models: dict[str, tuple[Any, dict[str, Any]]] = {}
    for model_id in config.MODEL_IDS:
        model_file, metadata_file = config.model_paths(model_id, models_path)
        try:
            estimator, metadata = load_model_with_metadata(model_file, metadata_file)
        except TrainingError as exc:
            raise EvaluationError(f"Chargement du modèle {model_id} impossible : {exc}") from exc
        _validate_model_metadata(model_id, metadata, test_set)
        loaded_models[model_id] = (estimator, metadata)

    final_model_file, final_metadata_file = config.final_model_paths(models_path)
    try:
        _, final_metadata = load_model_with_metadata(final_model_file, final_metadata_file)
    except TrainingError as exc:
        raise EvaluationError(f"Chargement du modèle final impossible : {exc}") from exc
    if final_metadata.get("model_id") != config.FINAL_MODEL_ID or final_metadata.get("is_final_model") is not True:
        raise EvaluationError(
            f"Le fichier final_model ne correspond pas au modèle final fixé à l'avance ({config.FINAL_MODEL_ID})."
        )
    _validate_model_metadata(config.FINAL_MODEL_ID, final_metadata, test_set)

    # 2) Ensemble de test : participant_03 uniquement, même ordre pour tous les modèles.
    records = discover_samples(dataset_dir, class_list)
    test_records = [record for record in records if record.participant in test_set]
    present_participants = {record.participant for record in test_records}
    if not test_records:
        raise EvaluationError(
            f"Aucune image de test pour {', '.join(sorted(test_set))} dans {dataset_dir}. "
            "Vérifiez le dataset et la séparation par participant."
        )
    if present_participants != test_set:
        raise EvaluationError(
            f"Participants de test manquants dans le dataset : {sorted(test_set - present_participants)}."
        )
    present_classes = {record.label for record in test_records}
    if present_classes != set(range(len(class_list))):
        missing = [class_list[index] for index in range(len(class_list)) if index not in present_classes]
        raise EvaluationError(
            f"Classes manquantes dans l'ensemble de test : {missing}. Complétez la collecte du participant de test."
        )

    silhouettes = [load_silhouette(record.path) for record in test_records]
    relative_paths = [record.relative_path for record in test_records]
    y_true = np.asarray([record.label for record in test_records], dtype=np.int64)
    test_samples = len(test_records)

    for directory in (metrics_dir, confusion_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # 3) Évaluation des quatre modèles dans des conditions identiques.
    results: dict[str, dict[str, Any]] = {}
    for model_id in config.MODEL_IDS:
        estimator, metadata = loaded_models[model_id]
        entry = _evaluate_single_model(model_id, estimator, metadata, silhouettes, y_true, class_list, relative_paths)
        results[model_id] = entry

    written: list[Path] = []
    generated_at = datetime.now(UTC).isoformat(timespec="seconds")

    # 4) Livrables par modèle.
    for model_id in config.MODEL_IDS:
        entry = results[model_id]
        matrix = np.asarray(entry["confusion_matrix"])

        csv_path = confusion_dir / f"{model_id}_confusion_matrix.csv"
        _write_confusion_csv(matrix, class_list, csv_path)
        written.append(csv_path)

        figure_path = confusion_dir / f"confusion_matrix_{model_id}.png"
        save_confusion_matrix_figure(matrix, class_list, model_id, entry["name"], figure_path)
        written.append(figure_path)

        report_path = metrics_dir / f"classification_report_{model_id}.txt"
        report_path.write_text(entry["classification_report_text"], encoding="utf-8")
        written.append(report_path)

        metrics_path = metrics_dir / f"{model_id}_metrics.json"
        metrics_path.write_text(
            json.dumps(_serializable_metrics(entry), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written.append(metrics_path)

        misclassified_payload = {
            "model_id": model_id,
            "name": entry["name"],
            "test_participants": sorted(test_set),
            "test_samples": test_samples,
            "misclassified_count": len(entry["misclassified"]),
            "top_confusions": entry["top_confusions"],
            "errors": entry["misclassified"],
        }
        misclassified_path = metrics_dir / f"{model_id}_misclassified.json"
        misclassified_path.write_text(json.dumps(misclassified_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(misclassified_path)

        errors_figure_path = figures_dir / f"misclassified_{model_id}.png"
        save_misclassified_examples(
            silhouettes,
            [dict(error) for error in entry["misclassified"]],
            class_list,
            model_id,
            entry["name"],
            errors_figure_path,
        )
        written.append(errors_figure_path)

    # 5) Tableau comparatif et graphiques.
    rows = build_comparison_rows(results)
    comparison_markdown = build_comparison_markdown(rows)
    comparison_md_path = metrics_dir / "model_comparison.md"
    comparison_md_path.write_text(comparison_markdown + "\n", encoding="utf-8")
    written.append(comparison_md_path)

    comparison_csv_path = metrics_dir / "model_comparison.csv"
    _write_comparison_csv(rows, comparison_csv_path)
    written.append(comparison_csv_path)

    metrics_chart_path = figures_dir / "comparison_metrics.png"
    save_comparison_metrics_chart(results, sorted(test_set), metrics_chart_path)
    written.append(metrics_chart_path)

    time_chart_path = figures_dir / "comparison_inference_time.png"
    save_inference_time_chart(results, time_chart_path)
    written.append(time_chart_path)

    # 6) Résumé JSON complet et résumé Markdown.
    combined_payload = {
        "generated_at": generated_at,
        "protocol": {
            "train_participants": list(config.TRAIN_PARTICIPANTS),
            "test_participants": sorted(test_set),
            "test_samples": test_samples,
            "classes": class_list,
            "final_model": config.FINAL_MODEL_ID,
            "final_model_name": config.MODEL_SPECS[config.FINAL_MODEL_ID]["name"],
            "test_used_for_training_or_tuning": False,
            "timing_scope": "extraction des caracteristiques + prediction (hors chargement image et segmentation)",
            "timing_warmup": "un appel non chronometre par modele avant la passe chronometree",
        },
        "models": {model_id: _serializable_metrics(results[model_id]) for model_id in config.MODEL_IDS},
    }
    combined_json_path = metrics_dir / "evaluation_metrics.json"
    combined_json_path.write_text(json.dumps(combined_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    written.append(combined_json_path)

    summary_markdown = _build_evaluation_summary(
        results,
        comparison_markdown,
        test_participants=sorted(test_set),
        test_samples=test_samples,
        generated_at=generated_at,
    )
    summary_path = metrics_dir / "evaluation_summary.md"
    summary_path.write_text(summary_markdown, encoding="utf-8")
    written.append(summary_path)

    return EvaluationArtifacts(
        results=results,
        output_dir=output_path,
        written_files=written,
        summary_markdown=summary_markdown,
    )


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Évalue M1 à M4 sur le participant de test réservé (participant_03), "
            "produit tableaux, matrices de confusion, graphiques et exemples d'erreurs."
        )
    )
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR, help="Dossier des modèles.")
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR, help="Dossier du dataset.")
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR, help="Dossier racine des résultats.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI de l'évaluation comparative."""
    args = _build_parser().parse_args(argv)
    try:
        artifacts = evaluate_models(models_dir=args.models_dir, dataset_dir=args.dataset, output_dir=args.output_dir)
    except (EvaluationError, TrainingError, FeatureError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    rows = build_comparison_rows(artifacts.results)
    print(build_comparison_markdown(rows))
    print()
    print(f"Fichiers générés ({len(artifacts.written_files)}) dans : {artifacts.output_dir}")
    print(
        "Modèle final : "
        f"{config.FINAL_MODEL_ID} ({config.MODEL_SPECS[config.FINAL_MODEL_ID]['name']}), "
        f"accuracy = {artifacts.results[config.FINAL_MODEL_ID]['accuracy']:.4f}, "
        f"F1 macro = {artifacts.results[config.FINAL_MODEL_ID]['macro_f1']:.4f}"
    )
    log_evaluation_run(artifacts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
