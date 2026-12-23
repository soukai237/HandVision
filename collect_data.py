"""Collecte interactive des silhouettes normalisées (64 x 64) pour le dataset.

Fonctionnalités :
* sélection interactive (ou par options) du participant, du geste et de la session ;
* webcam 640 x 480, ROI 300 x 300, calibration de l'arrière-plan avec ``b`` ;
* affichage de la ROI, de la différence, des masques avant/après morphologie,
  du contour retenu et de la silhouette normalisée ;
* enregistrement automatique (désactivable) ou manuel (``s`` / Espace) ;
* refus systématique des segmentations incorrectes (aucune main, main coupée
  par la ROI, silhouette anormale) et des quasi-doublons successifs ;
* noms de fichiers uniques indiquant la session : ``s01_0001.png`` ;
* contrôle automatique du dataset et résumé de collecte.

Les images du dataset ne sont jamais générées artificiellement : seules les
silhouettes réellement segmentées depuis la webcam sont écrites.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import config
from features import FeatureError, load_silhouette
from preprocessing import (
    CameraError,
    SegmentationResult,
    calibrate_background,
    draw_result_on_frame,
    extract_roi,
    open_camera,
    process_roi,
    read_camera_frame,
    render_stage_panel,
    validate_segmentation_quality,
)
from ui import TextLine, render_text_panel, save_png_unique, to_ascii

SESSION_NAME_PATTERN = re.compile(r"^s\d{2,}$")
DATASET_FILENAME_PATTERN = re.compile(r"^(s\d{2,})_(\d{4,})\.png$")
NEAR_DUPLICATE_CONSECUTIVE_IOU = 0.98

GREEN = (80, 220, 80)
ORANGE = (40, 170, 255)
RED = (70, 70, 240)
YELLOW = (60, 220, 240)
LIGHT = (235, 235, 235)
MUTED = (165, 165, 165)
CYAN = (230, 210, 60)


class CollectionError(ValueError):
    """Erreur de paramétrage de la collecte."""


# ---------------------------------------------------------------------------
# Noms de session, fichiers et quasi-doublons
# ---------------------------------------------------------------------------
def validate_session_name(session: str) -> str:
    """Normalise et valide un nom de session (``s01``, ``s02``, ...)."""
    if not isinstance(session, str):
        raise CollectionError("Le nom de session doit être une chaîne de caractères.")
    normalized = session.strip().lower()
    if not SESSION_NAME_PATTERN.fullmatch(normalized):
        raise CollectionError(
            f"Nom de session invalide : {session!r}. Format attendu : 's' suivi d'au moins "
            "deux chiffres (exemples : s01, s02, s10)."
        )
    return normalized


def next_session_name(dataset_dir: str | Path, participant: str) -> str:
    """Propose le prochain nom de session pour un participant (s01, s02, ...)."""
    participant_dir = Path(dataset_dir) / participant
    highest = 0
    if participant_dir.is_dir():
        for path in participant_dir.glob("*/*.png"):
            match = DATASET_FILENAME_PATTERN.fullmatch(path.name)
            if match:
                highest = max(highest, int(match.group(1)[1:]))
    return f"s{highest + 1:02d}"


def session_counts_for_participant(dataset_dir: str | Path, participant: str) -> dict[str, int]:
    """Compte les images PNG par session pour un participant (toutes classes)."""
    participant_dir = Path(dataset_dir) / participant
    counts: dict[str, int] = {}
    if not participant_dir.is_dir():
        return counts
    for path in participant_dir.glob("*/*.png"):
        match = DATASET_FILENAME_PATTERN.fullmatch(path.name)
        if match:
            session = match.group(1)
            counts[session] = counts.get(session, 0) + 1
    return dict(sorted(counts.items()))


def binary_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Intersection sur union (IoU) entre deux masques binaires de même taille."""
    if not isinstance(first, np.ndarray) or not isinstance(second, np.ndarray):
        raise CollectionError("Les silhouettes doivent être des tableaux NumPy.")
    if first.shape != second.shape:
        raise CollectionError(f"Formes incompatibles pour l'IoU : {first.shape} et {second.shape}.")
    foreground_a = first > 0
    foreground_b = second > 0
    union = int(np.count_nonzero(foreground_a | foreground_b))
    if union == 0:
        return 1.0
    intersection = int(np.count_nonzero(foreground_a & foreground_b))
    return intersection / float(union)


def is_near_duplicate(
    candidate: np.ndarray,
    recent_silhouettes: Sequence[np.ndarray],
    iou_threshold: float = config.NEAR_DUPLICATE_IOU,
) -> bool:
    """Indique si ``candidate`` est quasi identique à une silhouette récente (IoU >= seuil)."""
    if not 0.0 < iou_threshold <= 1.0:
        raise CollectionError("Le seuil d'IoU doit être dans ]0, 1].")
    return any(binary_iou(candidate, previous) >= iou_threshold for previous in recent_silhouettes)


# ---------------------------------------------------------------------------
# Session de collecte (logique testable sans webcam)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SaveOutcome:
    """Résultat d'une tentative d'enregistrement d'une silhouette."""

    saved: bool
    path: Path | None
    message: str
    reasons: tuple[str, ...] = ()


class CollectionSession:
    """Gère les compteurs, les contrôles qualité et l'écriture des PNG d'une session."""

    def __init__(
        self,
        dataset_dir: str | Path,
        participant: str,
        gesture: str,
        session: str,
        *,
        target: int = config.TARGET_IMAGES_PER_GESTURE,
        near_duplicate_threshold: float = config.NEAR_DUPLICATE_IOU,
        history_size: int = config.NEAR_DUPLICATE_HISTORY,
    ) -> None:
        if participant not in config.PARTICIPANTS:
            raise CollectionError(
                f"Participant invalide : {participant!r}. Attendu : {', '.join(config.PARTICIPANTS)}."
            )
        if gesture not in config.CLASSES:
            raise CollectionError(f"Geste invalide : {gesture!r}. Attendu : {', '.join(config.CLASSES)}.")
        if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
            raise CollectionError("La cible d'images par geste doit être un entier positif.")
        if not 0.0 < near_duplicate_threshold <= 1.0:
            raise CollectionError("Le seuil de quasi-doublon doit être dans ]0, 1].")
        if isinstance(history_size, bool) or not isinstance(history_size, int) or history_size < 1:
            raise CollectionError("La taille de l'historique anti-doublon doit être positive.")

        self.dataset_dir = Path(dataset_dir)
        self.participant = participant
        self.gesture = gesture
        self.session = validate_session_name(session)
        self.target = target
        self.near_duplicate_threshold = near_duplicate_threshold
        self.target_dir = self.dataset_dir / participant / gesture
        self.target_dir.mkdir(parents=True, exist_ok=True)

        self._recent: deque[np.ndarray] = deque(maxlen=history_size)
        existing_files = sorted(
            (path for path in self.target_dir.glob("*.png") if path.is_file()),
            key=lambda path: path.name.lower(),
        )
        self._saved_count = len(existing_files)
        self._next_sequence = 1

        for path in existing_files:
            match = DATASET_FILENAME_PATTERN.fullmatch(path.name)
            if match and match.group(1) == self.session:
                self._next_sequence = max(self._next_sequence, int(match.group(2)) + 1)
        for path in existing_files[-history_size:]:
            try:
                self._recent.append(load_silhouette(path))
            except FeatureError:
                continue

    @property
    def saved_count(self) -> int:
        """Nombre total d'images déjà présentes dans le dossier du geste."""
        return self._saved_count

    @property
    def remaining(self) -> int:
        """Nombre d'images encore nécessaires pour atteindre la cible."""
        return max(0, self.target - self._saved_count)

    @property
    def target_reached(self) -> bool:
        """Vrai si la cible est atteinte ou dépassée pour ce geste."""
        return self._saved_count >= self.target

    @property
    def recent_silhouettes(self) -> list[np.ndarray]:
        """Copie de l'historique des dernières silhouettes enregistrées."""
        return [silhouette.copy() for silhouette in self._recent]

    def _next_path(self) -> Path:
        while True:
            filename = f"{self.session}_{self._next_sequence:04d}.png"
            candidate = self.target_dir / filename
            if not candidate.exists():
                return candidate
            self._next_sequence += 1

    def attempt_save(self, result: SegmentationResult | None) -> SaveOutcome:
        """Contrôle puis enregistre la silhouette si et seulement si elle est valide.

        Une segmentation incorrecte ou un quasi-doublon n'est jamais écrit.
        """
        if result is None:
            return SaveOutcome(False, None, "Refuse : aucune main detectee.", ("aucune main detectee",))

        quality_issues = validate_segmentation_quality(result)
        if quality_issues:
            reasons = tuple(issue.replace("é", "e").replace("è", "e") for issue in quality_issues)
            return SaveOutcome(
                False,
                None,
                "Refuse : " + " ; ".join(reasons) + ".",
                reasons,
            )

        assert result.silhouette is not None  # garanti par validate_segmentation_quality
        silhouette = result.silhouette
        if is_near_duplicate(silhouette, list(self._recent), self.near_duplicate_threshold):
            return SaveOutcome(
                False,
                None,
                "Refuse : quasi identique a une image recente (variez la pose).",
                ("quasi-doublon",),
            )

        path = self._next_path()
        if not cv2.imwrite(str(path), silhouette):
            return SaveOutcome(False, None, f"Erreur d'ecriture : {path.name}", ("ecriture",))

        self._recent.append(silhouette.copy())
        self._saved_count += 1
        self._next_sequence += 1
        return SaveOutcome(
            True,
            path,
            f"Enregistre : {path.name} ({self._saved_count}/{self.target})",
            (),
        )


# ---------------------------------------------------------------------------
# Vérification automatique du dataset
# ---------------------------------------------------------------------------
@dataclass
class DatasetReport:
    """Résultat du contrôle automatique du dataset."""

    dataset_dir: Path
    counts: dict[str, dict[str, int]]
    sessions_by_participant: dict[str, list[str]]
    participants_found: list[str]
    total_images: int
    valid_images: int
    expected_total: int
    target_per_class: int
    min_sessions: int
    classes: list[str]
    participants: list[str]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def conforms(self) -> bool:
        """Vrai si aucune erreur bloquante n'a été relevée."""
        return not self.errors


def validate_dataset(
    dataset_dir: str | Path = config.DATASET_DIR,
    *,
    expected_participants: Sequence[str] = config.PARTICIPANTS,
    expected_classes: Sequence[str] = config.CLASSES,
    target: int = config.TARGET_IMAGES_PER_GESTURE,
    min_sessions: int = config.MIN_SESSIONS_PER_PARTICIPANT,
    count_tolerance: int = config.CLASS_COUNT_TOLERANCE,
    expected_size: tuple[int, int] = (config.IMAGE_SIZE, config.IMAGE_SIZE),
) -> DatasetReport:
    """Contrôle complétude, lisibilité, dimensions, binarité, doublons, équilibre et sessions.

    Les erreurs rendent le dataset non conforme ; les avertissements (ex. :
    quasi-doublons successifs) sont signalés sans bloquer.
    """
    if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
        raise CollectionError("La cible par classe doit être un entier positif.")
    root = Path(dataset_dir)
    counts: dict[str, dict[str, int]] = {
        participant: {class_name: 0 for class_name in expected_classes} for participant in expected_participants
    }
    sessions: dict[str, set[str]] = {participant: set() for participant in expected_participants}
    errors: list[str] = []
    warnings: list[str] = []
    participants_found: list[str] = []
    total_images = 0
    valid_images = 0
    expected_total = len(expected_participants) * len(expected_classes) * target
    expected_height, expected_width = expected_size
    first_by_hash: dict[str, str] = {}
    candidates: list[str] = []

    if not root.is_dir():
        errors.append(f"Dossier dataset introuvable : {root}.")
    else:
        for child in sorted(root.iterdir(), key=lambda path: path.name):
            if child.is_dir() and child.name.startswith("participant_"):
                if child.name not in expected_participants:
                    errors.append(f"Participant hors protocole (ignoré) : {child.name}.")
                else:
                    participants_found.append(child.name)

        for participant in expected_participants:
            participant_dir = root / participant
            if not participant_dir.is_dir():
                errors.append(f"Participant manquant : {participant} (dossier absent).")
                continue
            candidates.append(participant)

            for child in sorted(participant_dir.iterdir(), key=lambda path: path.name):
                if child.is_dir() and child.name not in expected_classes:
                    errors.append(f"Classe non reconnue (ignorée) : {participant}/{child.name}.")

            for class_name in expected_classes:
                class_dir = participant_dir / class_name
                relative_dir = f"{participant}/{class_name}"
                if not class_dir.is_dir():
                    errors.append(f"Dossier de classe manquant : {relative_dir}.")
                    continue
                image_files = sorted(
                    (path for path in class_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png"),
                    key=lambda path: path.name.lower(),
                )
                counts[participant][class_name] = len(image_files)
                total_images += len(image_files)
                if not image_files:
                    errors.append(f"Classe vide : {relative_dir} (0/{target} images).")
                    continue

                previous_valid: tuple[np.ndarray, str] | None = None
                for image_path in image_files:
                    relative_file = f"{relative_dir}/{image_path.name}"
                    name_match = DATASET_FILENAME_PATTERN.fullmatch(image_path.name)
                    if name_match:
                        sessions[participant].add(name_match.group(1))
                    else:
                        errors.append(f"Nom de fichier sans session valide (attendu sXX_NNNN.png) : {relative_file}.")

                    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        errors.append(f"Image illisible : {relative_file}.")
                        continue
                    if image.shape != (expected_height, expected_width):
                        errors.append(
                            f"Dimensions incorrectes : {relative_file} ({image.shape[1]}x{image.shape[0]}, "
                            f"attendu {expected_width}x{expected_height})."
                        )
                        continue
                    if not np.all((image == 0) | (image == 255)):
                        errors.append(f"Image non binaire (0/255 attendus) : {relative_file}.")
                        continue
                    if not np.any(image):
                        errors.append(f"Silhouette vide : {relative_file}.")
                        continue

                    valid_images += 1
                    digest = hashlib.sha256(image.tobytes()).hexdigest()
                    if digest in first_by_hash:
                        errors.append(f"Doublon exact : {relative_file} (identique a {first_by_hash[digest]}).")
                    else:
                        first_by_hash[digest] = relative_file

                    if (
                        previous_valid is not None
                        and binary_iou(image, previous_valid[0]) >= NEAR_DUPLICATE_CONSECUTIVE_IOU
                    ):
                        warnings.append(
                            f"Quasi-doublon successif (IoU >= {NEAR_DUPLICATE_CONSECUTIVE_IOU:.2f}) : "
                            f"{previous_valid[1]} et {relative_file}."
                        )
                    previous_valid = (image, relative_file)

                class_count = len(image_files)
                if 0 < class_count < target:
                    errors.append(f"Classe incomplete : {relative_dir} ({class_count}/{target} images).")

            participant_counts = counts[participant]
            participant_total = sum(participant_counts.values())
            expected_participant_total = len(expected_classes) * target
            if participant_total < expected_participant_total:
                errors.append(
                    f"Participant incomplet : {participant} ({participant_total}/{expected_participant_total} images)."
                )

            present_counts = [participant_counts[class_name] for class_name in expected_classes]
            if present_counts and max(present_counts) > 0:
                spread = max(present_counts) - min(present_counts)
                if spread > count_tolerance:
                    detail = ", ".join(f"{name}={participant_counts[name]}" for name in expected_classes)
                    errors.append(
                        f"Deséquilibre des classes pour {participant} : ecart max-min = {spread} "
                        f"(tolerance {count_tolerance}) [{detail}]."
                    )

            if len(sessions[participant]) < min_sessions:
                errors.append(
                    f"Sessions insuffisantes pour {participant} : {len(sessions[participant])} "
                    f"session(s) detectee(s), minimum {min_sessions}."
                )

    return DatasetReport(
        dataset_dir=root,
        counts=counts,
        sessions_by_participant={participant: sorted(sessions[participant]) for participant in expected_participants},
        participants_found=participants_found,
        total_images=total_images,
        valid_images=valid_images,
        expected_total=expected_total,
        target_per_class=target,
        min_sessions=min_sessions,
        classes=list(expected_classes),
        participants=list(expected_participants),
        errors=errors,
        warnings=warnings,
    )


def format_dataset_summary(report: DatasetReport) -> str:
    """Met en forme le résumé de collecte et les résultats des contrôles automatiques."""
    status = "CONFORME" if report.conforms else "NON CONFORME"
    lines = [
        "=== Resume du dataset ===",
        f"Dossier : {report.dataset_dir}",
        f"Images trouvees : {report.total_images} / {report.expected_total} (valides : {report.valid_images})",
        f"Conformite : {status} ({len(report.errors)} erreur(s), {len(report.warnings)} avertissement(s))",
        "Decompte par participant (images / attendu, sessions, par geste) :",
    ]
    per_participant_expected = report.target_per_class * len(report.classes)
    for participant in report.participants:
        counts = report.counts.get(participant, {})
        total = sum(counts.values())
        sessions = report.sessions_by_participant.get(participant, [])
        session_text = ", ".join(sessions) if sessions else "aucune"
        class_text = ", ".join(
            f"{class_name} {counts.get(class_name, 0)}/{report.target_per_class}" for class_name in report.classes
        )
        lines.append(f"  {participant} : {total}/{per_participant_expected} | sessions: {session_text} | {class_text}")
    if report.errors:
        lines.append(f"Erreurs ({len(report.errors)}) :")
        lines.extend(f"  - {error}" for error in report.errors)
    if report.warnings:
        lines.append(f"Avertissements ({len(report.warnings)}) :")
        lines.extend(f"  - {warning}" for warning in report.warnings)
    return "\n".join(lines)


def format_collection_overview(
    dataset_dir: str | Path = config.DATASET_DIR,
    target: int = config.TARGET_IMAGES_PER_GESTURE,
) -> str:
    """Aperçu léger (sans lecture d'images) de l'état de la collecte par participant."""
    root = Path(dataset_dir)
    lines = [f"Etat de la collecte dans {root} :"]
    for participant in config.PARTICIPANTS:
        counts: dict[str, int] = {}
        for class_name in config.CLASSES:
            class_dir = root / participant / class_name
            counts[class_name] = (
                sum(1 for path in class_dir.glob("*.png") if path.is_file()) if class_dir.is_dir() else 0
            )
        sessions = session_counts_for_participant(root, participant)
        session_text = ", ".join(f"{name} ({count})" for name, count in sessions.items()) or "aucune"
        total = sum(counts.values())
        expected = target * len(config.CLASSES)
        class_text = ", ".join(f"{name} {counts[name]}/{target}" for name in config.CLASSES)
        lines.append(f"  {participant} : {total}/{expected} | sessions: {session_text} | {class_text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sélection interactive
# ---------------------------------------------------------------------------
def prompt_participant() -> str:
    """Demande le participant (1 à 3 ou participant_XX) au clavier."""
    print("Participants disponibles :")
    for index, participant in enumerate(config.PARTICIPANTS, start=1):
        print(f"  {index}. {participant}")
    while True:
        answer = input("Participant [1-3] : ").strip().lower()
        if answer.isdigit() and 1 <= int(answer) <= len(config.PARTICIPANTS):
            return config.PARTICIPANTS[int(answer) - 1]
        if answer in config.PARTICIPANTS:
            return answer
        print("  Choix invalide : entrez 1, 2, 3 ou le nom exact du participant.")


def prompt_gesture() -> str:
    """Demande le geste (numéro ou nom) au clavier."""
    print("Gestes disponibles :")
    for index, gesture in enumerate(config.CLASSES, start=1):
        print(f"  {index}. {gesture} ({config.GESTURE_COMMANDS[gesture]})")
    while True:
        answer = input("Geste [1-5 ou nom] : ").strip().lower()
        if answer.isdigit() and 1 <= int(answer) <= len(config.CLASSES):
            return config.CLASSES[int(answer) - 1]
        if answer in config.CLASSES:
            return answer
        print("  Choix invalide : entrez un numéro de 1 à 5 ou le nom exact du geste.")


def prompt_session(dataset_dir: str | Path, participant: str) -> str:
    """Propose la prochaine session et permet d'en saisir une autre."""
    default = next_session_name(dataset_dir, participant)
    existing = session_counts_for_participant(dataset_dir, participant)
    if existing:
        print(
            "Sessions existantes pour "
            f"{participant} : " + ", ".join(f"{name} ({count} images)" for name, count in existing.items())
        )
    else:
        print(f"Aucune session existante pour {participant}.")
    print("Utilisez au moins deux sessions distinctes par participant (ex. s01 puis s02).")
    while True:
        answer = input(f"Session [{default}] : ").strip()
        candidate = answer if answer else default
        try:
            return validate_session_name(candidate)
        except CollectionError as exc:
            print(f"  {exc}")


# ---------------------------------------------------------------------------
# Boucle de collecte avec webcam
# ---------------------------------------------------------------------------
def _collection_left_panel(
    session: CollectionSession,
    feedback: str,
    feedback_color: tuple[int, int, int],
    auto_capture: bool,
) -> np.ndarray:
    count_color = GREEN if session.target_reached else YELLOW
    count_text = (
        f"Objectif atteint : {session.saved_count}/{session.target} (gere ce geste)"
        if session.target_reached
        else f"Enregistrees : {session.saved_count}/{session.target} (reste {session.remaining})"
    )
    lines = [
        TextLine(
            f"COLLECTE | {session.participant} | {session.gesture} | session {session.session}",
            CYAN,
            0.56,
            1,
            4,
        ),
        TextLine(count_text, count_color, 0.62, 1, 4),
        TextLine(
            f"Auto: {'ON' if auto_capture else 'OFF'} (a) | ESPACE/s: sauvegarder | "
            "b: calibrer | c: capture etapes | q: quitter",
            MUTED,
            0.42,
            1,
            4,
        ),
        TextLine(feedback, feedback_color, 0.46, 1, 2),
    ]
    return render_text_panel(640, 120, lines, background=(28, 28, 30), padding=10)


def _collection_right_panel(
    participant: str,
    sessions_text: str,
    background_ready: bool,
    target: int,
) -> np.ndarray:
    calibration_line = (
        TextLine("Calibration OK : realisez le geste dans la ROI.", GREEN, 0.48, 1, 4)
        if background_ready
        else TextLine("Calibration requise : main hors ROI puis touche b.", ORANGE, 0.48, 1, 4)
    )
    lines = [
        TextLine("CONSIGNES DE COLLECTE", CYAN, 0.54, 1, 5),
        calibration_line,
        TextLine(
            "Une seule main dans la ROI, poignet visible ; variez position, distance et orientation.",
            LIGHT,
            0.43,
            1,
            4,
        ),
        TextLine(
            f"Objectif : {target} images par geste et par participant, au moins 2 sessions distinctes.",
            LIGHT,
            0.43,
            1,
            4,
        ),
        TextLine(f"Sessions de {participant} : {sessions_text}", MUTED, 0.43, 1, 2),
    ]
    return render_text_panel(660, 160, lines, background=(28, 28, 30), padding=10)


def run_collection(
    dataset_dir: str | Path,
    participant: str,
    gesture: str,
    session_name: str,
    *,
    camera_index: int = config.CAMERA_INDEX,
    target: int = config.TARGET_IMAGES_PER_GESTURE,
    screenshots_dir: str | Path = config.SCREENSHOTS_DIR,
) -> int:
    """Lance la collecte webcam interactive pour un participant, un geste et une session."""
    base_dir = Path(dataset_dir)
    session = CollectionSession(base_dir, participant, gesture, session_name, target=target)
    capture = open_camera(camera_index)
    window_name = config.COLLECT_WINDOW_NAME
    window_created = False
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        window_created = True
        background: np.ndarray | None = None
        auto_capture = True
        last_auto_time = 0.0
        feedback = "Appuyez sur b (main retiree de la ROI) pour calibrer."
        feedback_color = ORANGE
        sessions = session_counts_for_participant(base_dir, participant)
        sessions_text = ", ".join(f"{name} ({count})" for name, count in sessions.items()) or "aucune"

        print(f"Collecte : {participant} / {gesture} / session {session_name} (cible {target} images).")
        print("Touches : b=calibrer, a=auto, s/ESPACE=sauvegarder, c=capture etapes, q=quitter.")
        print("Retirez la main de la ROI puis appuyez sur b pour calibrer l'arriere-plan.")

        while True:
            frame = read_camera_frame(capture)
            roi = extract_roi(frame)

            result: SegmentationResult | None = None
            if background is None:
                annotated = cv2.rectangle(
                    frame.copy(),
                    (config.ROI_X, config.ROI_Y),
                    (config.ROI_X + config.ROI_WIDTH - 1, config.ROI_Y + config.ROI_HEIGHT - 1),
                    (0, 165, 255),
                    2,
                )
            else:
                result = process_roi(
                    roi,
                    background,
                    threshold=config.THRESHOLD,
                    blur_kernel=config.GAUSSIAN_KERNEL,
                    morph_kernel=config.MORPH_KERNEL,
                    min_area=config.MIN_CONTOUR_AREA,
                    output_size=config.IMAGE_SIZE,
                    roi_origin=(config.ROI_X, config.ROI_Y),
                )
                annotated = draw_result_on_frame(frame, result)

            now = time.perf_counter()
            if (
                background is not None
                and result is not None
                and auto_capture
                and not session.target_reached
                and (now - last_auto_time) >= config.AUTO_CAPTURE_INTERVAL_S
            ):
                last_auto_time = now
                outcome = session.attempt_save(result)
                if outcome.saved:
                    feedback = outcome.message
                    feedback_color = GREEN
                    sessions = session_counts_for_participant(base_dir, participant)
                    sessions_text = ", ".join(f"{name} ({count})" for name, count in sessions.items()) or "aucune"
                elif "quasi identique" not in outcome.message and "aucune main" not in outcome.message:
                    feedback = outcome.message
                    feedback_color = ORANGE

            stage_panel = render_stage_panel(result, tile_size=220, columns=3)
            left_info = _collection_left_panel(session, to_ascii(feedback), feedback_color, auto_capture)
            right_info = _collection_right_panel(participant, sessions_text, background is not None, target)
            left_column = np.vstack([annotated, left_info])
            right_column = np.vstack([stage_panel, right_info])
            dashboard = np.hstack([left_column, right_column])

            cv2.imshow(window_name, dashboard)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord(config.KEY_QUIT), 27):
                break
            if key == ord(config.KEY_CALIBRATE):
                background = calibrate_background(extract_roi(frame), blur_kernel=config.GAUSSIAN_KERNEL)
                last_auto_time = 0.0
                feedback = "Calibration OK : main retiree, geste dans la ROI."
                feedback_color = GREEN
            elif key == ord(config.KEY_AUTO):
                auto_capture = not auto_capture
                last_auto_time = time.perf_counter()
                feedback = f"Auto-capture {'activee' if auto_capture else 'desactivee'}."
                feedback_color = CYAN
            elif key in (ord(config.KEY_SAVE), ord(" ")):
                if background is None or result is None:
                    feedback = "Refuse : calibrez d'abord avec b (main hors ROI)."
                    feedback_color = ORANGE
                elif session.target_reached:
                    feedback = f"Objectif atteint ({session.target}/{session.target}) : geste termine."
                    feedback_color = YELLOW
                else:
                    outcome = session.attempt_save(result)
                    feedback = outcome.message
                    feedback_color = GREEN if outcome.saved else ORANGE
                    if outcome.saved:
                        sessions = session_counts_for_participant(base_dir, participant)
                        sessions_text = ", ".join(f"{name} ({count})" for name, count in sessions.items()) or "aucune"
            elif key == ord(config.KEY_CAPTURE):
                if background is None or result is None:
                    feedback = "Refuse : calibrez d'abord avec b avant la capture."
                    feedback_color = ORANGE
                    continue
                panel_hires = render_stage_panel(result, tile_size=300, columns=3)
                try:
                    saved_path = save_png_unique(panel_hires, "pipeline", Path(screenshots_dir))
                    feedback = f"Capture etapes : {saved_path.name}"
                    feedback_color = GREEN
                except (OSError, RuntimeError) as exc:
                    feedback = f"Erreur capture : {exc}"
                    feedback_color = RED

            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        capture.release()
        if window_created:
            cv2.destroyAllWindows()

    report = validate_dataset(base_dir, target=target)
    print(f"Session terminee : {session.saved_count} image(s) dans {session.target_dir}.")
    print(format_dataset_summary(report))
    return 0


def _collection_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collecte interactive des silhouettes 64 x 64 avec la webcam. "
            "Sans options, le participant, le geste et la session sont demandés au clavier."
        )
    )
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR, help="Dossier du dataset.")
    parser.add_argument("--participant", choices=config.PARTICIPANTS, help="Participant (participant_01 à _03).")
    parser.add_argument("--gesture", choices=config.CLASSES, help="Geste à collecter.")
    parser.add_argument("--session", help="Nom de session (s01, s02, ...).")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Indice de webcam.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Vérifie le dataset existant, affiche le résumé et quitte (code 0 si conforme).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI de la collecte et de la vérification du dataset."""
    args = _collection_parser().parse_args(argv)

    if args.check:
        report = validate_dataset(args.dataset)
        print(format_dataset_summary(report))
        return 0 if report.conforms else 1

    try:
        print(format_collection_overview(args.dataset))
        print()
        participant = args.participant or prompt_participant()
        gesture = args.gesture or prompt_gesture()
        session_name = (
            validate_session_name(args.session) if args.session else prompt_session(args.dataset, participant)
        )
        return run_collection(
            args.dataset,
            participant,
            gesture,
            session_name,
            camera_index=args.camera,
        )
    except (CollectionError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
    except CameraError as exc:
        print(f"Erreur caméra : {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nCollecte interrompue.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
