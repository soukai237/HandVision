"""Tests unitaires de collect_data.py (sessions, anti-doublon, validation du dataset)."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import (
    make_empty_roi,
    make_hand_roi,
    synthetic_silhouette,
    write_synthetic_dataset,
)

import collect_data as cd
import config
import features as ft
import preprocessing as pp


@pytest.fixture(scope="module")
def three_per_class_dataset(tmp_path_factory) -> Path:
    """Mini-dataset synthétique conforme pour une cible de 3 images par classe (tmp uniquement)."""
    root = tmp_path_factory.mktemp("collect_base") / "dataset"
    return write_synthetic_dataset(root, samples_per_class=3)


def _clone(base: Path, tmp_path: Path, name: str = "dataset") -> Path:
    target = tmp_path / name
    shutil.copytree(base, target)
    return target


def _pose(
    background: np.ndarray,
    center: tuple[float, float],
    scale: float,
    angle: float = 0.0,
    gesture: str = "fist",
) -> pp.SegmentationResult:
    roi = make_hand_roi(gesture, center=center, scale=scale, angle=angle)
    return pp.process_roi(roi, background)


def _valid_result(label: int, variant: int) -> pp.SegmentationResult:
    """Résultat de segmentation valide construit autour d'une silhouette synthétique 64 x 64."""
    silhouette = synthetic_silhouette(label, variant, 0)
    mask = np.zeros((300, 300), dtype=np.uint8)
    contour = np.array([[[100, 100]], [[180, 100]], [[180, 180]], [[100, 180]]], dtype=np.int32)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    result = pp.SegmentationResult(
        roi_bgr=np.full((300, 300, 3), 40, dtype=np.uint8),
        preprocessed_gray=np.zeros((300, 300), dtype=np.uint8),
        difference=np.zeros((300, 300), dtype=np.uint8),
        mask_before_morphology=mask.copy(),
        mask_after_morphology=mask.copy(),
        retained_contour_mask=mask,
        largest_contour=contour,
        bbox=(100, 100, 81, 81),
        contour_area=6400.0,
        hand_detected=True,
        silhouette=silhouette,
    )
    assert pp.validate_segmentation_quality(result) == []
    return result


# ---------------------------------------------------------------------------
# Sessions, noms de fichiers, IoU
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("s01", "s01"), (" S02 ", "s02"), ("s100", "s100"), ("S09", "s09")],
)
def test_validate_session_name_accepts_and_normalizes(raw, expected):
    assert cd.validate_session_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "s1", "session1", "01", "s-1", "s01a", "s 01", None, 1])
def test_validate_session_name_rejects_invalid_values(raw):
    with pytest.raises(cd.CollectionError):
        cd.validate_session_name(raw)  # type: ignore[arg-type]


def test_next_session_name_and_session_counts(tmp_path):
    root = tmp_path / "dataset"
    assert cd.next_session_name(root, "participant_01") == "s01"
    assert cd.session_counts_for_participant(root, "participant_01") == {}

    fist_dir = root / "participant_01" / "fist"
    open_dir = root / "participant_01" / "open_hand"
    fist_dir.mkdir(parents=True)
    open_dir.mkdir(parents=True)
    for name in ("s01_0001.png", "s02_0003.png"):
        (fist_dir / name).write_bytes(b"png")
    (open_dir / "s02_0001.png").write_bytes(b"png")
    # fichiers ignorés (nom non conforme)
    (fist_dir / "notes.png").write_bytes(b"png")
    (open_dir / "x_0001.png").write_bytes(b"png")

    assert cd.next_session_name(root, "participant_01") == "s03"
    assert cd.session_counts_for_participant(root, "participant_01") == {"s01": 1, "s02": 2}
    assert cd.next_session_name(root, "participant_02") == "s01"


def test_binary_iou_and_near_duplicate_rules():
    a = np.zeros((10, 10), dtype=np.uint8)
    a[0:5, 0:5] = 255
    identical = a.copy()
    disjoint = np.zeros((10, 10), dtype=np.uint8)
    disjoint[5:10, 5:10] = 255
    half_overlap = np.zeros((10, 10), dtype=np.uint8)
    half_overlap[0:5, 2:7] = 255  # intersection 15, union 35

    assert cd.binary_iou(a, identical) == 1.0
    assert cd.binary_iou(a, disjoint) == 0.0
    assert cd.binary_iou(a, half_overlap) == pytest.approx(15 / 35)
    assert cd.binary_iou(np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)) == 1.0

    with pytest.raises(cd.CollectionError):
        cd.binary_iou(a, np.zeros((9, 10), dtype=np.uint8))
    with pytest.raises(cd.CollectionError):
        cd.binary_iou(a, "pas un tableau")  # type: ignore[arg-type]

    assert cd.is_near_duplicate(a, [identical], 0.96) is True
    assert cd.is_near_duplicate(a, [disjoint, half_overlap], 0.96) is False
    assert cd.is_near_duplicate(a, [], 0.96) is False
    assert cd.is_near_duplicate(a, [half_overlap], 0.42) is True
    assert cd.is_near_duplicate(a, [half_overlap], 0.43) is False
    assert cd.is_near_duplicate(a, [identical], 1.0) is True
    for bad_threshold in (0.0, -0.1, 1.01):
        with pytest.raises(cd.CollectionError):
            cd.is_near_duplicate(a, [], bad_threshold)


# ---------------------------------------------------------------------------
# CollectionSession : refus des mauvaises segmentations et des quasi-doublons
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "overrides",
    [
        {"participant": "participant_09"},
        {"gesture": "wave"},
        {"session": "bad"},
        {"target": 0},
        {"target": True},
        {"near_duplicate_threshold": 0.0},
        {"near_duplicate_threshold": 1.5},
        {"history_size": 0},
        {"history_size": True},
    ],
)
def test_collection_session_validates_parameters(tmp_path, overrides):
    arguments = {
        "participant": "participant_01",
        "gesture": "fist",
        "session": "s01",
        **overrides,
    }
    with pytest.raises(cd.CollectionError):
        cd.CollectionSession(tmp_path / "dataset", **arguments)


def test_collection_session_refuses_bad_segmentation_near_duplicates_and_saves_valid(tmp_path, calibrated_background):
    session = cd.CollectionSession(tmp_path / "dataset", "participant_01", "fist", "s01", target=3)
    assert session.saved_count == 0 and session.remaining == 3 and session.target_reached is False
    assert session.recent_silhouettes == []

    # aucune main / résultat absent : jamais enregistré
    none_outcome = session.attempt_save(None)
    assert none_outcome.saved is False and none_outcome.path is None
    assert "aucune main" in none_outcome.reasons[0]

    no_hand = pp.process_roi(make_empty_roi(), calibrated_background)
    no_hand_outcome = session.attempt_save(no_hand)
    assert no_hand_outcome.saved is False and "aucune main" in no_hand_outcome.reasons[0]

    # main coupée par le bord de la ROI : refusée
    clipped = _pose(calibrated_background, (22, 150), 1.0)
    clipped_outcome = session.attempt_save(clipped)
    assert clipped_outcome.saved is False and clipped_outcome.path is None
    assert "main coupee par le bord de la ROI" in clipped_outcome.reasons
    assert list(session.target_dir.glob("*.png")) == []
    assert session.saved_count == 0

    # première pose valide
    first = _pose(calibrated_background, (150, 150), 1.0)
    assert pp.validate_segmentation_quality(first) == []
    saved1 = session.attempt_save(first)
    assert saved1.saved is True and saved1.path == session.target_dir / "s01_0001.png"
    assert saved1.path is not None and saved1.path.is_file()
    assert np.array_equal(ft.load_silhouette(saved1.path), first.silhouette)
    assert session.saved_count == 1 and session.remaining == 2

    # quasi-doublon successif (même pose) : refusé, aucun fichier écrit
    duplicate = session.attempt_save(first)
    assert duplicate.saved is False and duplicate.path is None
    assert "quasi-doublon" in duplicate.reasons
    assert sorted(path.name for path in session.target_dir.glob("*.png")) == ["s01_0001.png"]

    # variations de forme (poses différentes) : acceptées, noms uniques
    second_result = _valid_result(0, 1)
    second = session.attempt_save(second_result)
    assert second.saved is True and second.path is not None and second.path.name == "s01_0002.png"
    third = session.attempt_save(_valid_result(0, 2))
    assert third.saved is True and third.path is not None and third.path.name == "s01_0003.png"
    assert session.saved_count == 3 and session.remaining == 0 and session.target_reached is True
    assert sorted(path.name for path in session.target_dir.glob("*.png")) == [
        "s01_0001.png",
        "s01_0002.png",
        "s01_0003.png",
    ]
    for path in session.target_dir.glob("*.png"):
        silhouette = ft.load_silhouette(path)  # 64 x 64, binaire, non vide
        assert silhouette.shape == (64, 64)


def test_collection_session_resumes_numbering_and_reloads_history(tmp_path, calibrated_background):
    root = tmp_path / "dataset"
    session = cd.CollectionSession(root, "participant_01", "fist", "s01", target=4)
    pose_a = _valid_result(0, 0)
    pose_b = _valid_result(0, 1)
    pose_c = _valid_result(0, 2)
    pose_d = _valid_result(0, 4)
    assert session.attempt_save(pose_a).saved and session.attempt_save(pose_b).saved

    # reprise de la même session : compteur et numérotation continuent
    resumed = cd.CollectionSession(root, "participant_01", "fist", "s01", target=4)
    assert resumed.saved_count == 2 and resumed.remaining == 2
    assert len(resumed.recent_silhouettes) == 2
    # l'historique anti-doublon est rechargé : la pose A reste refusée
    refused = resumed.attempt_save(pose_a)
    assert refused.saved is False and "quasi-doublon" in refused.reasons
    third = resumed.attempt_save(pose_c)
    assert third.saved is True and third.path is not None and third.path.name == "s01_0003.png"

    # nouvelle session pour le même geste : la cible tient compte de l'existant
    new_session = cd.CollectionSession(root, "participant_01", "fist", "s02", target=4)
    assert new_session.saved_count == 3 and new_session.session == "s02"
    assert new_session.attempt_save(pose_a).saved is False  # quasi-doublon rechargé
    fourth = new_session.attempt_save(pose_d)
    assert fourth.saved is True and fourth.path is not None and fourth.path.name == "s02_0001.png"
    assert new_session.saved_count == 4 and new_session.target_reached is True
    assert sorted(path.name for path in (root / "participant_01" / "fist").glob("*.png")) == [
        "s01_0001.png",
        "s01_0002.png",
        "s01_0003.png",
        "s02_0001.png",
    ]


def test_collection_session_history_window_limits_duplicate_check(tmp_path, calibrated_background):
    session = cd.CollectionSession(tmp_path / "dataset", "participant_01", "open_hand", "s01", target=5, history_size=1)
    pose_a = _valid_result(3, 0)
    pose_b = _valid_result(3, 1)
    assert session.attempt_save(pose_b).saved is True  # la plus récente est conservée
    assert session.attempt_save(pose_a).saved is True
    # une seule silhouette conservée (pose A) : pose B redevient acceptable
    again = session.attempt_save(pose_b)
    assert again.saved is True and again.path is not None and again.path.name == "s01_0003.png"
    assert len(session.recent_silhouettes) == 1
    assert np.array_equal(session.recent_silhouettes[0], pose_b.silhouette)


# ---------------------------------------------------------------------------
# Validation automatique du dataset
# ---------------------------------------------------------------------------
def test_validate_dataset_conform_report_and_summaries(three_per_class_dataset, capsys):
    report = cd.validate_dataset(three_per_class_dataset, target=3, min_sessions=2, count_tolerance=0)

    assert report.conforms is True
    assert report.errors == [] and report.warnings == []
    assert report.total_images == 45 and report.valid_images == 45 and report.expected_total == 45
    assert report.participants_found == list(config.PARTICIPANTS)
    assert report.counts == {p: {c: 3 for c in config.CLASSES} for p in config.PARTICIPANTS}
    assert report.sessions_by_participant == {p: ["s01", "s02"] for p in config.PARTICIPANTS}

    summary = cd.format_dataset_summary(report)
    assert "Conformite : CONFORME (0 erreur(s), 0 avertissement(s))" in summary
    assert "45 / 45" in summary
    for participant in config.PARTICIPANTS:
        assert participant in summary
    for class_name in config.CLASSES:
        assert f"{class_name} 3/3" in summary
    assert "Erreurs (" not in summary and "Avertissements (" not in summary

    overview = cd.format_collection_overview(three_per_class_dataset, target=3)
    assert "participant_01 : 15/15" in overview
    assert "sessions: s01 (10), s02 (5)" in overview


def test_validate_dataset_missing_or_empty_root(tmp_path):
    report = cd.validate_dataset(tmp_path / "absent", target=3)
    assert report.conforms is False
    assert any("Dossier dataset introuvable" in error for error in report.errors)
    assert report.total_images == 0 and report.valid_images == 0
    assert report.expected_total == 3 * 5 * 3
    assert "NON CONFORME" in cd.format_dataset_summary(report)

    empty = tmp_path / "empty"
    empty.mkdir()
    empty_report = cd.validate_dataset(empty, target=3)
    assert empty_report.conforms is False
    assert sum("Participant manquant" in error for error in empty_report.errors) == 3

    with pytest.raises(cd.CollectionError):
        cd.validate_dataset(empty, target=0)
    with pytest.raises(cd.CollectionError):
        cd.validate_dataset(empty, target=True)  # type: ignore[arg-type]


def test_validate_dataset_reports_unknown_entries_and_missing_class(three_per_class_dataset, tmp_path):
    root = _clone(three_per_class_dataset, tmp_path)
    (root / "participant_04" / "fist").mkdir(parents=True)
    (root / "participant_01" / "wave").mkdir()
    shutil.rmtree(root / "participant_02" / "open_hand")

    report = cd.validate_dataset(root, target=3, count_tolerance=0)

    assert report.conforms is False
    assert report.participants_found == ["participant_01", "participant_02", "participant_03"]
    assert any("Participant hors protocole" in e and "participant_04" in e for e in report.errors)
    assert any("Classe non reconnue" in e and "participant_01/wave" in e for e in report.errors)
    assert "Dossier de classe manquant : participant_02/open_hand." in report.errors
    assert report.counts["participant_02"]["open_hand"] == 0
    assert "Participant incomplet : participant_02 (12/15 images)." in report.errors
    assert any("Deséquilibre des classes pour participant_02" in e and "open_hand=0" in e for e in report.errors)
    # participant_01 et participant_03 restent complets
    assert not any("participant_01 (" in e for e in report.errors)
    assert not any("participant_03" in e for e in report.errors)


def test_validate_dataset_reports_file_level_anomalies(three_per_class_dataset, tmp_path):
    root = _clone(three_per_class_dataset, tmp_path)

    (root / "participant_01" / "fist" / "s02_0002.png").write_bytes(b"pas une image PNG")
    assert cv2.imwrite(str(root / "participant_01" / "one_finger" / "s01_0001.png"), np.zeros((32, 48), dtype=np.uint8))
    non_binary = synthetic_silhouette(2, 0, 0)
    non_binary[non_binary > 0] = 128
    assert cv2.imwrite(str(root / "participant_01" / "two_fingers" / "s01_0001.png"), non_binary)
    assert cv2.imwrite(str(root / "participant_01" / "open_hand" / "s01_0001.png"), np.zeros((64, 64), dtype=np.uint8))
    thumbs = root / "participant_01" / "thumbs_up" / "s01_0001.png"
    thumbs.rename(thumbs.with_name("image_0001.png"))

    report = cd.validate_dataset(root, target=3, count_tolerance=0)

    assert report.conforms is False
    expected_errors = {
        "Image illisible : participant_01/fist/s02_0002.png.",
        "Dimensions incorrectes : participant_01/one_finger/s01_0001.png (48x32, attendu 64x64).",
        "Image non binaire (0/255 attendus) : participant_01/two_fingers/s01_0001.png.",
        "Silhouette vide : participant_01/open_hand/s01_0001.png.",
        "Nom de fichier sans session valide (attendu sXX_NNNN.png) : participant_01/thumbs_up/image_0001.png.",
    }
    assert expected_errors <= set(report.errors)
    assert len(report.errors) == 5
    assert report.total_images == 45 and report.valid_images == 41
    # les compteurs par classe restent basés sur les fichiers présents
    assert report.counts["participant_01"] == {class_name: 3 for class_name in config.CLASSES}


def test_validate_dataset_detects_exact_duplicates_imbalance_and_missing_sessions(three_per_class_dataset, tmp_path):
    # Doublon exact (même contenu binaire dans la même classe)
    duplicates_root = _clone(three_per_class_dataset, tmp_path, "duplicates")
    source = duplicates_root / "participant_01" / "fist" / "s01_0001.png"
    target = duplicates_root / "participant_01" / "fist" / "s02_0002.png"
    shutil.copyfile(source, target)
    report = cd.validate_dataset(duplicates_root, target=3, count_tolerance=0)
    assert report.conforms is False
    assert (
        "Doublon exact : participant_01/fist/s02_0002.png "
        "(identique a participant_01/fist/s01_0001.png)." in report.errors
    )

    # Déséquilibre + classe et participant incomplets
    imbalance_root = _clone(three_per_class_dataset, tmp_path, "imbalance")
    (imbalance_root / "participant_01" / "fist" / "s01_0003.png").unlink()
    report = cd.validate_dataset(imbalance_root, target=3, count_tolerance=0)
    assert report.counts["participant_01"]["fist"] == 2
    assert "Classe incomplete : participant_01/fist (2/3 images)." in report.errors
    assert "Participant incomplet : participant_01 (14/15 images)." in report.errors
    assert any("Deséquilibre des classes pour participant_01" in error and "fist=2" in error for error in report.errors)
    tolerant = cd.validate_dataset(imbalance_root, target=3, count_tolerance=1)
    assert not any("Deséquilibre" in error for error in tolerant.errors)
    assert "Classe incomplete : participant_01/fist (2/3 images)." in tolerant.errors

    # Sessions insuffisantes (une seule session s01 pour tout le monde)
    single_session = write_synthetic_dataset(tmp_path / "single_session", samples_per_class=3, session_cycle=False)
    report = cd.validate_dataset(single_session, target=3, min_sessions=2, count_tolerance=0)
    assert report.conforms is False
    assert sum("Sessions insuffisantes" in error for error in report.errors) == 3
    assert "Sessions insuffisantes pour participant_01 : 1 session(s) detectee(s), minimum 2." in report.errors
    assert report.sessions_by_participant["participant_01"] == ["s01"]


def test_validate_dataset_warns_on_consecutive_near_duplicate(three_per_class_dataset, tmp_path):
    root = _clone(three_per_class_dataset, tmp_path, "near_duplicate")
    first = root / "participant_03" / "open_hand" / "s01_0001.png"
    second = root / "participant_03" / "open_hand" / "s01_0003.png"
    image = cv2.imread(str(first), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    ys, xs = np.nonzero(image)
    image[ys[0], xs[0]] = 0  # un seul pixel retiré : IoU > 0.98 mais pas doublon exact
    assert cv2.imwrite(str(second), image)

    report = cd.validate_dataset(root, target=3, count_tolerance=0)

    assert report.conforms is True  # un avertissement ne bloque pas
    assert len(report.warnings) == 1
    assert "Quasi-doublon successif (IoU >= 0.98)" in report.warnings[0]
    assert "participant_03/open_hand/s01_0001.png" in report.warnings[0]
    assert "participant_03/open_hand/s01_0003.png" in report.warnings[0]
    summary = cd.format_dataset_summary(report)
    assert "CONFORME (0 erreur(s), 1 avertissement(s))" in summary
    assert "Avertissements (1) :" in summary


# ---------------------------------------------------------------------------
# Sélection interactive, panneaux et CLI
# ---------------------------------------------------------------------------
def test_prompts_validate_inputs_and_propose_defaults(monkeypatch, tmp_path, capsys):
    answers = iter(["9", "participant_02"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cd.prompt_participant() == "participant_02"
    output = capsys.readouterr().out
    assert "Choix invalide" in output and "participant_01" in output

    answers = iter(["0", "two_fingers"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cd.prompt_gesture() == "two_fingers"
    assert "Choix invalide" in capsys.readouterr().out

    answers = iter(["2"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cd.prompt_gesture() == "one_finger"

    dataset = tmp_path / "dataset"
    answers = iter([""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cd.prompt_session(dataset, "participant_01") == "s01"

    answers = iter(["session1", "S02"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cd.prompt_session(dataset, "participant_01") == "s02"
    output = capsys.readouterr().out
    assert "Aucune session existante" in output and "invalide" in output.lower()


def test_collection_panels_and_dashboard_dimensions(tmp_path):
    session = cd.CollectionSession(tmp_path / "dataset", "participant_02", "open_hand", "s02", target=50)
    left = cd._collection_left_panel(session, "Enregistre : s02_0001.png (1/50)", cd.GREEN, True)
    left_other = cd._collection_left_panel(session, "Refuse : aucune main", cd.ORANGE, False)
    right = cd._collection_right_panel("participant_02", "s02 (1)", True, 50)
    right_waiting = cd._collection_right_panel("participant_02", "aucune", False, 50)

    assert left.shape == (120, 640, 3) and left.dtype == np.uint8
    assert right.shape == (160, 660, 3) and right.dtype == np.uint8
    assert not np.array_equal(left, left_other)
    assert not np.array_equal(right, right_waiting)

    annotated = np.full((480, 640, 3), 40, dtype=np.uint8)
    stage = pp.render_stage_panel(None, tile_size=220, columns=3)
    dashboard = np.hstack([np.vstack([annotated, left]), np.vstack([stage, right])])
    assert dashboard.shape == (600, 1300, 3)


def test_collect_data_cli_check_and_invalid_session(tmp_path, capsys):
    synthetic = write_synthetic_dataset(tmp_path / "ds", samples_per_class=1)
    exit_code = cd.main(["--dataset", str(synthetic), "--check"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "NON CONFORME" in captured.out
    assert "participant_01" in captured.out and "fist 1/50" in captured.out

    exit_code = cd.main(
        [
            "--dataset",
            str(tmp_path / "absent"),
            "--participant",
            "participant_01",
            "--gesture",
            "fist",
            "--session",
            "session1",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Erreur" in captured.err and "session" in captured.err.lower()
    # le dossier dataset n'a pas été créé par une commande invalide
    assert not (tmp_path / "absent" / "participant_01").exists()


pytestmark = pytest.mark.integration
