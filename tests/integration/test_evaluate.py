"""Tests unitaires de evaluate.py (protocole strict, métriques réelles, livrables)."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import write_synthetic_dataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config
import evaluate
import features as ft
import train


@pytest.fixture(scope="module")
def evaluation_workspace(tmp_path_factory):
    """Mini-dataset synthétique (tmp), entraînement M1..M4 puis évaluation réelle du code."""
    root = tmp_path_factory.mktemp("evaluation_workspace")
    dataset = write_synthetic_dataset(root / "dataset", samples_per_class=2)
    bundle = ft.build_feature_matrices(dataset)
    models_dir = root / "models"
    train.train_all_models(bundle, models_dir)
    output_dir = root / "results"
    artifacts = evaluate.evaluate_models(models_dir=models_dir, dataset_dir=dataset, output_dir=output_dir)
    return {
        "root": root,
        "dataset": dataset,
        "bundle": bundle,
        "models_dir": models_dir,
        "output_dir": output_dir,
        "artifacts": artifacts,
    }


def _expected_artifacts() -> set[str]:
    expected: set[str] = {
        "metrics/model_comparison.md",
        "metrics/model_comparison.csv",
        "metrics/evaluation_metrics.json",
        "metrics/evaluation_summary.md",
        "figures/comparison_metrics.png",
        "figures/comparison_inference_time.png",
    }
    for model_id in config.MODEL_IDS:
        expected.update(
            {
                f"metrics/classification_report_{model_id}.txt",
                f"metrics/{model_id}_metrics.json",
                f"metrics/{model_id}_misclassified.json",
                f"confusion_matrices/{model_id}_confusion_matrix.csv",
                f"confusion_matrices/confusion_matrix_{model_id}.png",
                f"figures/misclassified_{model_id}.png",
            }
        )
    return expected


# ---------------------------------------------------------------------------
# Livrables complets
# ---------------------------------------------------------------------------
def test_evaluate_models_writes_all_expected_artifacts(evaluation_workspace):
    output_dir: Path = evaluation_workspace["output_dir"]
    artifacts: evaluate.EvaluationArtifacts = evaluation_workspace["artifacts"]

    written_relative = {path.relative_to(output_dir).as_posix() for path in artifacts.written_files}
    assert written_relative == _expected_artifacts()
    assert len(artifacts.written_files) == len(set(artifacts.written_files)) == 30
    for relative in written_relative:
        path = output_dir / relative
        assert path.is_file() and path.stat().st_size > 0, relative

    # toutes les figures PNG sont réellement lisibles et non vides
    image_files = sorted(output_dir.rglob("*.png"))
    assert len(image_files) == 10  # 4 matrices + 4 planches d'erreurs + 2 graphiques comparatifs
    for image_path in image_files:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        assert image is not None and image.shape[0] > 50 and image.shape[1] > 50, image_path.name
        assert int(image.max()) > 0, image_path.name


def test_evaluation_metrics_match_independent_recomputation(evaluation_workspace):
    output_dir: Path = evaluation_workspace["output_dir"]
    dataset: Path = evaluation_workspace["dataset"]
    bundle: ft.FeatureBundle = evaluation_workspace["bundle"]
    models_dir: Path = evaluation_workspace["models_dir"]

    combined = json.loads((output_dir / "metrics" / "evaluation_metrics.json").read_text(encoding="utf-8"))
    test_mask = bundle.participants == config.TEST_PARTICIPANTS[0]
    y_true = bundle.y[test_mask]
    test_paths = bundle.image_paths[test_mask].tolist()
    assert int(test_mask.sum()) == 10  # 5 gestes x 2 images pour participant_03
    assert y_true.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert all(path.startswith("participant_03/") for path in test_paths)

    for model_id in config.MODEL_IDS:
        metrics = json.loads((output_dir / "metrics" / f"{model_id}_metrics.json").read_text(encoding="utf-8"))
        assert combined["models"][model_id] == metrics

        estimator, metadata = train.load_model_with_metadata(*config.model_paths(model_id, models_dir))
        assert metadata["feature_type"] == config.MODEL_SPECS[model_id]["feature_type"]
        X = bundle.X_pixels if metadata["feature_type"] == "pixels" else bundle.X_hog
        y_pred = np.asarray(estimator.predict(X[test_mask]), dtype=np.int64)

        expected_accuracy = float(accuracy_score(y_true, y_pred))
        expected_precision, expected_recall, expected_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(5)), average="macro", zero_division=0
        )
        expected_matrix = confusion_matrix(y_true, y_pred, labels=list(range(5)))

        assert metrics["model_id"] == model_id
        assert metrics["feature_type"] == metadata["feature_type"]
        assert metrics["feature_dim"] == (4096 if metadata["feature_type"] == "pixels" else 1764)
        assert metrics["classifier_type"] == metadata["classifier_type"]
        assert metrics["classifier_params"] == metadata["classifier_params"]
        assert metrics["test_samples"] == 10
        assert metrics["accuracy"] == pytest.approx(expected_accuracy, abs=1e-12)
        assert metrics["macro_precision"] == pytest.approx(float(expected_precision), abs=1e-12)
        assert metrics["macro_recall"] == pytest.approx(float(expected_recall), abs=1e-12)
        assert metrics["macro_f1"] == pytest.approx(float(expected_f1), abs=1e-12)
        assert np.array_equal(np.asarray(metrics["confusion_matrix"]), expected_matrix)
        assert int(np.trace(expected_matrix)) / 10 == pytest.approx(metrics["accuracy"])
        assert int(expected_matrix.sum()) == 10
        assert np.all(np.asarray(metrics["confusion_matrix"]).sum(axis=1) == 2)  # 2 images par geste

        # cohérence du rapport de classification et des métriques par classe
        report = metrics["classification_report"]
        assert set(config.CLASSES) <= set(report)
        assert report["accuracy"] == pytest.approx(metrics["accuracy"])
        assert [entry["class"] for entry in metrics["per_class_metrics"]] == list(config.CLASSES)
        for entry in metrics["per_class_metrics"]:
            class_index = config.CLASS_TO_INDEX[entry["class"]]
            assert entry["support"] == 2
            tp = int(expected_matrix[class_index, class_index])
            column_sum = int(expected_matrix[:, class_index].sum())
            row_sum = int(expected_matrix[class_index, :].sum())
            expected_recall = tp / row_sum if row_sum else 0.0
            expected_precision = tp / column_sum if column_sum else 0.0
            assert entry["recall"] == pytest.approx(expected_recall, abs=1e-12)
            assert entry["precision"] == pytest.approx(expected_precision, abs=1e-12)
            assert entry["f1_score"] == pytest.approx(report[entry["class"]]["f1-score"], abs=1e-12)

        # temps d'inférence : positif, fini, agrégat cohérent
        assert np.isfinite(metrics["mean_inference_time_ms"]) and metrics["mean_inference_time_ms"] > 0
        assert metrics["total_inference_time_s"] > 0
        assert metrics["mean_inference_time_ms"] == pytest.approx(
            metrics["total_inference_time_s"] / 10 * 1000.0, rel=1e-9
        )

        # erreurs : cohérentes avec la matrice de confusion et les chemins réels du dataset
        misclassified = json.loads(
            (output_dir / "metrics" / f"{model_id}_misclassified.json").read_text(encoding="utf-8")
        )
        errors = misclassified["errors"]
        expected_error_count = int(expected_matrix.sum() - np.trace(expected_matrix))
        assert misclassified["misclassified_count"] == len(errors) == expected_error_count
        assert metrics["misclassified_count"] == expected_error_count
        error_pairs = [(error["true"], error["predicted"]) for error in errors]
        for true_index, true_name in enumerate(config.CLASSES):
            for predicted_index, predicted_name in enumerate(config.CLASSES):
                if true_index == predicted_index:
                    continue
                count = int(expected_matrix[true_index, predicted_index])
                assert error_pairs.count((true_name, predicted_name)) == count
        for error in errors:
            assert error["true"] != error["predicted"]
            assert error["true"] in config.CLASSES and error["predicted"] in config.CLASSES
            assert error["image"] == test_paths[error["sample_index"]]
            assert error["image"].startswith("participant_03/")
            assert (dataset / error["image"]).is_file()
        assert misclassified["test_participants"] == ["participant_03"]
        assert misclassified["test_samples"] == 10

        # matrice CSV : en-têtes + 5 lignes, mêmes valeurs que le JSON
        with (output_dir / "confusion_matrices" / f"{model_id}_confusion_matrix.csv").open(
            newline="", encoding="utf-8-sig"
        ) as handle:
            csv_rows = list(csv.reader(handle))
        assert csv_rows[0][0].startswith("vrai") and csv_rows[0][1:] == list(config.CLASSES)
        assert [row[0] for row in csv_rows[1:]] == list(config.CLASSES)
        csv_matrix = [[int(value) for value in row[1:]] for row in csv_rows[1:]]
        assert np.array_equal(np.asarray(csv_matrix), expected_matrix)

        # rapport texte présent
        report_text = (output_dir / "metrics" / f"classification_report_{model_id}.txt").read_text(encoding="utf-8")
        for class_name in config.CLASSES:
            assert class_name in report_text


def test_combined_json_protocol_and_comparison_table(evaluation_workspace):
    output_dir: Path = evaluation_workspace["output_dir"]
    artifacts: evaluate.EvaluationArtifacts = evaluation_workspace["artifacts"]
    combined = json.loads((output_dir / "metrics" / "evaluation_metrics.json").read_text(encoding="utf-8"))

    protocol = combined["protocol"]
    assert protocol["train_participants"] == ["participant_01", "participant_02"]
    assert protocol["test_participants"] == ["participant_03"]
    assert protocol["test_samples"] == 10
    assert protocol["classes"] == list(config.CLASSES)
    assert protocol["final_model"] == "M4"
    assert protocol["final_model_name"] == config.MODEL_SPECS["M4"]["name"]
    assert protocol["test_used_for_training_or_tuning"] is False
    assert "extraction" in protocol["timing_scope"] and "prediction" in protocol["timing_scope"]
    assert "non chronometre" in protocol["timing_warmup"]
    assert list(combined["models"]) == list(config.MODEL_IDS)
    assert "generated_at" in combined

    # CSV comparatif
    with (output_dir / "metrics" / "model_comparison.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["model_id"] for row in rows] == ["M1", "M2", "M3", "M4"]
    for row in rows:
        metrics = combined["models"][row["model_id"]]
        assert row["accuracy"] == f"{metrics['accuracy']:.6f}"
        assert row["precision_macro"] == f"{metrics['macro_precision']:.6f}"
        assert row["rappel_macro"] == f"{metrics['macro_recall']:.6f}"
        assert row["f1_macro"] == f"{metrics['macro_f1']:.6f}"
        assert row["temps_moyen_ms"] == f"{metrics['mean_inference_time_ms']:.6f}"
        assert int(row["echantillons_test"]) == 10
        assert row["modele"] == metrics["name"]

    # Markdown comparatif
    markdown = (output_dir / "metrics" / "model_comparison.md").read_text(encoding="utf-8")
    lines = [line for line in markdown.splitlines() if line.strip()]
    assert len(lines) == 6  # en-tête + séparateur + 4 modèles
    assert "| M1 |" in markdown and "| M4 (final) |" in markdown
    assert "Temps moyen (ms/image)" in markdown
    assert artifacts.summary_markdown.count("M4 (final)") >= 1

    # Résumé Markdown : construit à partir des résultats réels
    summary = (output_dir / "metrics" / "evaluation_summary.md").read_text(encoding="utf-8")
    assert summary == artifacts.summary_markdown
    assert "participant_03" in summary
    assert "10" in summary
    assert "### Effet de la représentation (pixels bruts vs HOG)" in summary
    assert "### Effet du classifieur (k-NN vs SVM)" in summary
    assert "### Meilleures valeurs observées" in summary
    assert "### Principales confusions et erreurs" in summary
    for model_id in config.MODEL_IDS:
        assert f"{model_id} - {config.MODEL_SPECS[model_id]['name']}" in summary
        metrics = combined["models"][model_id]
        assert f"{metrics['accuracy']:.4f}" in summary
    # aucune valeur inventée : les deltas publiés correspondent aux métriques JSON
    m1 = combined["models"]["M1"]
    m3 = combined["models"]["M3"]
    delta_accuracy = m3["accuracy"] - m1["accuracy"]
    delta_f1 = m3["macro_f1"] - m1["macro_f1"]
    assert f"accuracy {delta_accuracy:+.4f} pt" in summary
    assert f"F1 macro {delta_f1:+.4f} pt" in summary


def test_evaluation_is_deterministic_across_two_runs(evaluation_workspace, tmp_path):
    second_output = tmp_path / "results_second_run"
    second = evaluate.evaluate_models(
        models_dir=evaluation_workspace["models_dir"],
        dataset_dir=evaluation_workspace["dataset"],
        output_dir=second_output,
    )
    first = evaluation_workspace["artifacts"]
    for model_id in config.MODEL_IDS:
        assert second.results[model_id]["accuracy"] == first.results[model_id]["accuracy"]
        assert second.results[model_id]["macro_f1"] == first.results[model_id]["macro_f1"]
        assert np.array_equal(second.results[model_id]["confusion_matrix"], first.results[model_id]["confusion_matrix"])
        assert second.results[model_id]["misclassified"] == first.results[model_id]["misclassified"]
        assert np.array_equal(second.results[model_id]["y_pred"], first.results[model_id]["y_pred"])


# ---------------------------------------------------------------------------
# Protections du protocole
# ---------------------------------------------------------------------------
def _copy_models(evaluation_workspace, tmp_path: Path) -> Path:
    target = tmp_path / "models_copy"
    shutil.copytree(evaluation_workspace["models_dir"], target)
    return target


def _patch_json(path: Path, updater) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    updater(payload)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize(
    ("model_id", "updater", "expected_message"),
    [
        (
            "M1",
            lambda meta: meta["training_participants"].append("participant_03"),
            "Fuite de données",
        ),
        (
            "M2",
            lambda meta: meta["split_protocol"].update({"test_used_for_training_or_tuning": True}),
            "Protocole invalide",
        ),
        (
            "M3",
            lambda meta: meta.update({"feature_type": "pixels"}),
            "Dimension de caractéristiques incohérente",
        ),
        (
            "M4",
            lambda meta: meta.update({"classifier_type": "knn"}),
            "Classifieur incohérent",
        ),
        (
            "M4",
            lambda meta: meta["training_participants"].clear(),
            "Participants d'entraînement absents",
        ),
    ],
)
def test_evaluate_models_rejects_metadata_violating_protocol(
    evaluation_workspace, tmp_path, model_id, updater, expected_message
):
    models_dir = _copy_models(evaluation_workspace, tmp_path)
    _, metadata_path = config.model_paths(model_id, models_dir)
    _patch_json(metadata_path, updater)
    with pytest.raises(evaluate.EvaluationError, match=expected_message):
        evaluate.evaluate_models(
            models_dir=models_dir,
            dataset_dir=evaluation_workspace["dataset"],
            output_dir=tmp_path / "output",
        )


def test_evaluate_models_rejects_invalid_final_model_or_arguments(evaluation_workspace, tmp_path):
    models_dir = _copy_models(evaluation_workspace, tmp_path)
    _patch_json(models_dir / "final_model.json", lambda meta: meta.update({"model_id": "M1"}))
    with pytest.raises(evaluate.EvaluationError, match="final_model"):
        evaluate.evaluate_models(
            models_dir=models_dir,
            dataset_dir=evaluation_workspace["dataset"],
            output_dir=tmp_path / "output_final",
        )

    # le participant de test ne peut pas appartenir à l'entraînement
    with pytest.raises(evaluate.EvaluationError, match="participants d'entraînement"):
        evaluate.evaluate_models(
            models_dir=evaluation_workspace["models_dir"],
            dataset_dir=evaluation_workspace["dataset"],
            output_dir=tmp_path / "output_overlap",
            test_participants=("participant_02",),
        )
    with pytest.raises(evaluate.EvaluationError):
        evaluate.evaluate_models(
            models_dir=evaluation_workspace["models_dir"],
            dataset_dir=evaluation_workspace["dataset"],
            output_dir=tmp_path / "output_empty",
            test_participants=(),
        )
    with pytest.raises(evaluate.EvaluationError, match="config.CLASSES"):
        evaluate.evaluate_models(
            models_dir=evaluation_workspace["models_dir"],
            dataset_dir=evaluation_workspace["dataset"],
            output_dir=tmp_path / "output_classes",
            classes=("fist",),
        )


def test_evaluate_models_requires_test_participant_images(evaluation_workspace, tmp_path):
    training_only_dataset = write_synthetic_dataset(
        tmp_path / "dataset_train_only", samples_per_class=2, participants=config.TRAIN_PARTICIPANTS
    )
    with pytest.raises(evaluate.EvaluationError, match="Aucune image de test"):
        evaluate.evaluate_models(
            models_dir=evaluation_workspace["models_dir"],
            dataset_dir=training_only_dataset,
            output_dir=tmp_path / "output",
        )


# ---------------------------------------------------------------------------
# Aides : sélection des erreurs, figures, libellés
# ---------------------------------------------------------------------------
def test_select_error_examples_prefers_varied_class_pairs():
    errors = [
        {"sample_index": 0, "image": "a", "true": "fist", "predicted": "open_hand"},
        {"sample_index": 1, "image": "b", "true": "fist", "predicted": "open_hand"},
        {"sample_index": 2, "image": "c", "true": "fist", "predicted": "open_hand"},
        {"sample_index": 3, "image": "d", "true": "one_finger", "predicted": "two_fingers"},
        {"sample_index": 4, "image": "e", "true": "thumbs_up", "predicted": "fist"},
    ]
    selected = evaluate._select_error_examples(errors, max_examples=4)
    assert len(selected) == 4
    # les trois premières erreurs alternent les paires (fist->open_hand et one_finger->two_fingers)
    assert [(item["true"], item["predicted"]) for item in selected[:2]] == [
        ("fist", "open_hand"),
        ("one_finger", "two_fingers"),
    ]
    assert len(evaluate._select_error_examples(errors, max_examples=2)) == 2
    assert evaluate._select_error_examples(errors, max_examples=0) == []
    assert evaluate._select_error_examples([], max_examples=3) == []


def test_misclassified_figure_handles_no_errors_and_real_errors(tmp_path):
    silhouettes = [np.zeros((64, 64), dtype=np.uint8) for _ in range(3)]
    for index, silhouette in enumerate(silhouettes):
        silhouette[10 + index : 40 + index, 20:44] = 255

    no_error_path = evaluate.save_misclassified_examples(
        silhouettes, [], list(config.CLASSES), "M1", "Pixels bruts + k-NN", tmp_path / "no_error.png"
    )
    assert no_error_path.is_file() and no_error_path.stat().st_size > 1000
    assert cv2.imread(str(no_error_path)) is not None

    errors = [
        {"sample_index": 0, "image": "participant_03/fist/s01_0001.png", "true": "fist", "predicted": "open_hand"},
        {"sample_index": 2, "image": "participant_03/open_hand/s01_0003.png", "true": "open_hand", "predicted": "fist"},
    ]
    error_path = evaluate.save_misclassified_examples(
        silhouettes, errors, list(config.CLASSES), "M4", "HOG + SVM (RBF)", tmp_path / "errors.png", max_examples=8
    )
    assert error_path.is_file() and error_path.stat().st_size > 1000
    assert cv2.imread(str(error_path)) is not None


def test_comparison_helpers_labels_and_markdown(evaluation_workspace):
    results = evaluation_workspace["artifacts"].results
    rows = evaluate.build_comparison_rows(results)
    assert [row["model_id"] for row in rows] == ["M1", "M2", "M3", "M4"]
    assert rows[0]["representation"] == "Pixels bruts (4096)"
    assert rows[1]["representation"] == "Pixels bruts (4096)"
    assert rows[2]["representation"] == "HOG (1764)"
    assert rows[3]["representation"] == "HOG (1764)"
    assert rows[0]["classificateur"] == "k-NN (k=5)"
    assert rows[1]["classificateur"] == "SVM RBF (C=10, gamma='scale')"
    for row, model_id in zip(rows, config.MODEL_IDS, strict=True):
        assert row["accuracy"] == results[model_id]["accuracy"]
        assert row["f1_macro"] == results[model_id]["macro_f1"]
        assert row["temps_moyen_ms"] == results[model_id]["mean_inference_time_ms"]
        assert row["echantillons_test"] == 10
    markdown = evaluate.build_comparison_markdown(rows)
    assert markdown.splitlines()[0].startswith("| Modèle | Représentation | Classificateur | Accuracy |")
    assert len(markdown.splitlines()) == 6
    assert markdown.count("(final)") == 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_evaluate_cli_error_then_success(evaluation_workspace, tmp_path, capsys):
    absent = tmp_path / "absent"
    exit_code = evaluate.main(
        ["--models-dir", str(absent), "--dataset", str(absent), "--output-dir", str(tmp_path / "out_err")]
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Erreur" in captured.err

    output_dir = tmp_path / "out_cli"
    exit_code = evaluate.main(
        [
            "--models-dir",
            str(evaluation_workspace["models_dir"]),
            "--dataset",
            str(evaluation_workspace["dataset"]),
            "--output-dir",
            str(output_dir),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "| M1 |" in captured.out and "| M4 (final) |" in captured.out
    assert "Modèle final : M4" in captured.out
    assert "Fichiers générés (30)" in captured.out
    assert (output_dir / "metrics" / "evaluation_metrics.json").is_file()


pytestmark = pytest.mark.integration
