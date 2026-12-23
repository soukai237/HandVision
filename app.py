"""Application temps réel de reconnaissance de gestes de la main.

Déroulement pour chaque frame :
    webcam -> ROI 300 x 300 -> prétraitement -> segmentation -> morphologie
    -> contour -> silhouette 64 x 64 -> caractéristiques du modèle final (HOG)
    -> prédiction SVM -> stabilisation (deque de 5 + Counter, majorité >= 3)
    -> déclenchement unique d'une commande -> interface OpenCV.

Règles importantes :
* aucune segmentation ni classification avant la calibration (touche ``b``) ;
* en l'absence de main : affichage « Aucune main », aucun appel au
  classificateur, réinitialisation de l'historique et réarmement des commandes ;
* une commande n'est déclenchée qu'une fois par geste confirmé ; le retrait de
  la main réarme la même commande ;
* ``s`` enregistre une capture d'écran réelle du tableau de bord, ``q`` quitte.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import config
from preprocessing import (
    CameraError,
    PreprocessingError,
    SegmentationResult,
    calibrate_background,
    draw_result_on_frame,
    draw_roi,
    extract_roi,
    open_camera,
    process_roi,
    read_camera_frame,
    render_stage_panel,
)
from tracking import opik_tracker
from train import TrainingError, load_model_with_metadata, predict_gesture
from ui import TextLine, render_text_panel, save_png_unique

LOGGER = logging.getLogger(__name__)

GREEN = (80, 220, 80)
ORANGE = (40, 170, 255)
RED = (70, 70, 240)
YELLOW = (60, 220, 240)
CYAN = (230, 210, 60)
LIGHT = (235, 235, 235)
MUTED = (165, 165, 165)


# ---------------------------------------------------------------------------
# Stabilisation temporelle
# ---------------------------------------------------------------------------
class GestureStabilizer:
    """Lisse les prédictions avec les cinq dernières valeurs (deque + Counter).

    La classe majoritaire n'est retournée qu'une fois l'historique complet
    (5 prédictions) et si au moins 3 prédictions concordent. Sinon ``None`` est
    retourné. ``reset`` vide l'historique lorsque la main disparaît.
    """

    def __init__(
        self,
        window_size: int = config.STABILIZATION_WINDOW,
        min_votes: int = config.STABILIZATION_MIN_VOTES,
    ) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError("La fenêtre de stabilisation doit être un entier positif.")
        if isinstance(min_votes, bool) or not isinstance(min_votes, int) or not 1 <= min_votes <= window_size:
            raise ValueError("Le nombre minimal de votes doit être compris entre 1 et la taille de fenêtre.")
        self.window_size = window_size
        self.min_votes = min_votes
        self._history: deque[str] = deque(maxlen=window_size)

    @property
    def history(self) -> tuple[str, ...]:
        """Copie ordonnée (ancienne -> récente) des prédictions conservées."""
        return tuple(self._history)

    @property
    def sample_count(self) -> int:
        """Nombre de prédictions actuellement dans l'historique."""
        return len(self._history)

    @property
    def ready(self) -> bool:
        """Vrai lorsque la fenêtre contient assez de prédictions pour décider."""
        return len(self._history) >= self.window_size

    def update(self, prediction: str) -> str | None:
        """Ajoute une prédiction et retourne le geste confirmé, ou ``None``."""
        self._history.append(str(prediction))
        if len(self._history) < self.window_size:
            return None
        counts = Counter(self._history)
        label, votes = counts.most_common(1)[0]
        if votes >= self.min_votes:
            return label
        return None

    def votes_for(self, label: str) -> int:
        """Nombre de voix actuelles pour un libellé dans la fenêtre."""
        return Counter(self._history)[label]

    def reset(self) -> None:
        """Vide l'historique (retrait de la main, recalibration)."""
        self._history.clear()


# ---------------------------------------------------------------------------
# Commandes déclenchées
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CommandEvent:
    """Événement de déclenchement d'une commande (une seule fois par confirmation)."""

    gesture: str
    command: str
    timestamp: str


class GestureCommander:
    """Déclenche une commande une seule fois par geste confirmé, réarmée au retrait.

    * ``on_confirmed_gesture`` ignore ``None`` (stabilisation en cours) et les
      confirmations répétées du même geste ;
    * un geste différent déclenche sa propre commande une fois ;
    * ``on_hand_lost`` (ou ``rearm``) autorise à nouveau le déclenchement du
      même geste lorsque la main réapparaît.
    """

    def __init__(
        self,
        command_map: Mapping[str, str] = config.GESTURE_COMMANDS,
        history_size: int = 3,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        if history_size < 1:
            raise ValueError("La taille de l'historique des commandes doit être positive.")
        self._command_map = {str(gesture): str(command) for gesture, command in command_map.items()}
        self._clock = clock
        self._active_gesture: str | None = None
        self._last_event: CommandEvent | None = None
        self._history: deque[CommandEvent] = deque(maxlen=history_size)
        self._total_triggers = 0

    @property
    def active_gesture(self) -> str | None:
        """Geste actuellement verrouillé (``None`` si la commande est réarmée)."""
        return self._active_gesture

    @property
    def last_event(self) -> CommandEvent | None:
        """Dernier événement déclenché (conservé pour l'affichage)."""
        return self._last_event

    @property
    def history(self) -> tuple[CommandEvent, ...]:
        """Derniers événements déclenchés (ordre chronologique)."""
        return tuple(self._history)

    @property
    def total_triggers(self) -> int:
        """Nombre total de déclenchements depuis le lancement."""
        return self._total_triggers

    def on_confirmed_gesture(self, gesture: str | None) -> CommandEvent | None:
        """Traite un geste confirmé ; retourne l'événement uniquement au 1er déclenchement."""
        if gesture is None:
            return None
        if gesture not in self._command_map:
            raise ValueError(f"Geste sans commande associée : {gesture!r}.")
        if gesture == self._active_gesture:
            return None
        event = CommandEvent(
            gesture=gesture,
            command=self._command_map[gesture],
            timestamp=self._clock().strftime("%H:%M:%S"),
        )
        self._active_gesture = gesture
        self._last_event = event
        self._history.append(event)
        self._total_triggers += 1
        return event

    def rearm(self) -> None:
        """Réarme les commandes sans effacer l'historique d'affichage."""
        self._active_gesture = None

    def on_hand_lost(self) -> None:
        """Réarme la commande courante lorsque la main disparaît."""
        self.rearm()


# ---------------------------------------------------------------------------
# Moteur de reconnaissance (sans dépendance à l'interface)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RecognitionOutcome:
    """Décision complète pour une frame (main présente ou non)."""

    hand_detected: bool
    raw_gesture: str | None
    confirmed_gesture: str | None
    command_event: CommandEvent | None
    stabilizer_count: int
    stabilizer_window: int


class RealtimeRecognizer:
    """Articule prédiction, stabilisation et déclenchement des commandes.

    Le prédicteur est injectable (utilisé tel quel en production, remplacé par
    un faux prédicteur dans les tests unitaires). Sans main (``silhouette is
    None``), le prédicteur n'est jamais appelé.
    """

    def __init__(
        self,
        model: Any,
        metadata: Mapping[str, Any],
        *,
        stabilizer: GestureStabilizer | None = None,
        commander: GestureCommander | None = None,
        predictor: Callable[[Any, Mapping[str, Any], np.ndarray], str] = predict_gesture,
    ) -> None:
        if "feature_type" not in metadata or "classes" not in metadata:
            raise ValueError("Métadonnées du modèle incomplètes (feature_type et classes requis).")
        self.model = model
        self.metadata = dict(metadata)
        self.classes = tuple(str(name) for name in metadata["classes"])
        self.stabilizer = stabilizer or GestureStabilizer()
        self.commander = commander or GestureCommander()
        self._predictor = predictor

    def process(
        self,
        silhouette: np.ndarray | None,
        *,
        preprocessing_time_ms: float | None = None,
    ) -> RecognitionOutcome:
        """Traite une silhouette (ou ``None`` si aucune main n'est détectée).

        ``preprocessing_time_ms`` provient de la boucle applicative lorsque la
        segmentation a déjà été mesurée ; il n'est utilisé que pour le traçage
        optionnel et ne modifie jamais la décision.
        """
        started = time.perf_counter()
        if silhouette is None:
            self.stabilizer.reset()
            self.commander.on_hand_lost()
            outcome = RecognitionOutcome(
                hand_detected=False,
                raw_gesture=None,
                confirmed_gesture=None,
                command_event=None,
                stabilizer_count=self.stabilizer.sample_count,
                stabilizer_window=self.stabilizer.window_size,
            )
            duration_ms = (time.perf_counter() - started) * 1000.0
            self._trace_recognition(
                outcome,
                duration_ms=duration_ms,
                prediction_time_ms=None,
                stabilization_time_ms=duration_ms,
                preprocessing_time_ms=preprocessing_time_ms,
            )
            return outcome

        prediction_started = time.perf_counter()
        try:
            with opik_tracker.suppress_sync():
                raw_gesture = self._predictor(self.model, self.metadata, silhouette)
            prediction_time_ms = (time.perf_counter() - prediction_started) * 1000.0
            if raw_gesture not in self.classes:
                raise ValueError(f"Prédiction hors des classes connues : {raw_gesture!r}.")
            stabilization_started = time.perf_counter()
            confirmed = self.stabilizer.update(raw_gesture)
            event = self.commander.on_confirmed_gesture(confirmed)
            stabilization_time_ms = (time.perf_counter() - stabilization_started) * 1000.0
            if event is not None:
                LOGGER.info("Commande déclenchée : %s (%s)", event.command, event.gesture)
            outcome = RecognitionOutcome(
                hand_detected=True,
                raw_gesture=raw_gesture,
                confirmed_gesture=confirmed,
                command_event=event,
                stabilizer_count=self.stabilizer.sample_count,
                stabilizer_window=self.stabilizer.window_size,
            )
        except Exception as exc:
            self._trace_recognition_error(
                exc,
                duration_ms=(time.perf_counter() - started) * 1000.0,
                prediction_time_ms=(time.perf_counter() - prediction_started) * 1000.0,
                preprocessing_time_ms=preprocessing_time_ms,
            )
            raise
        self._trace_recognition(
            outcome,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            prediction_time_ms=prediction_time_ms,
            stabilization_time_ms=stabilization_time_ms,
            preprocessing_time_ms=preprocessing_time_ms,
        )
        return outcome

    def _trace_base_metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.metadata.get("model_id"),
            "model_name": self.metadata.get("name"),
            "feature_type": self.metadata.get("feature_type"),
            "classifier_type": self.metadata.get("classifier_type"),
            "feature_dim": self.metadata.get("feature_dim"),
        }

    def _trace_recognition(
        self,
        outcome: RecognitionOutcome,
        *,
        duration_ms: float,
        prediction_time_ms: float | None,
        stabilization_time_ms: float,
        preprocessing_time_ms: float | None,
    ) -> None:
        if not opik_tracker.is_enabled():
            return
        base = self._trace_base_metadata()
        spans: list[dict[str, Any]] = []
        if preprocessing_time_ms is not None:
            spans.append(
                {
                    "name": "preprocessing",
                    "duration_ms": float(preprocessing_time_ms),
                    "metadata": {
                        "roi_shape": [config.ROI_HEIGHT, config.ROI_WIDTH, 3],
                        "status": "ok",
                    },
                    "output": {"hand_detected": outcome.hand_detected},
                }
            )
        if prediction_time_ms is not None and outcome.hand_detected:
            spans.append(
                {
                    "name": "prediction",
                    "duration_ms": float(prediction_time_ms),
                    "metadata": base,
                    "output": {
                        "predicted_class": outcome.raw_gesture,
                        "expected_class": None,
                        "confirmed_gesture": outcome.confirmed_gesture,
                        "status": "ok",
                    },
                }
            )
        command = outcome.command_event.command if outcome.command_event is not None else None
        spans.append(
            {
                "name": "stabilization_command",
                "duration_ms": float(stabilization_time_ms),
                "metadata": {
                    "window": outcome.stabilizer_window,
                    "count": outcome.stabilizer_count,
                    "status": "ok",
                },
                "output": {
                    "confirmed_gesture": outcome.confirmed_gesture,
                    "command": command,
                },
            }
        )
        metadata = {
            **base,
            "hand_detected": outcome.hand_detected,
            "predicted_class": outcome.raw_gesture,
            "expected_class": None,
            "confirmed_gesture": outcome.confirmed_gesture,
            "command": command,
            "stabilizer_count": outcome.stabilizer_count,
            "stabilizer_window": outcome.stabilizer_window,
            "status": "ok",
            "duration_ms": round(duration_ms, 3),
        }
        opik_tracker.record_recognition_async(metadata, spans, tags=["realtime"])

    def _trace_recognition_error(
        self,
        exc: BaseException,
        *,
        duration_ms: float,
        prediction_time_ms: float,
        preprocessing_time_ms: float | None,
    ) -> None:
        if not opik_tracker.is_enabled():
            return
        base = self._trace_base_metadata()
        error_info = opik_tracker.error_info_from_exception(exc)
        spans: list[dict[str, Any]] = []
        if preprocessing_time_ms is not None:
            spans.append(
                {
                    "name": "preprocessing",
                    "duration_ms": float(preprocessing_time_ms),
                    "metadata": {"status": "ok"},
                    "output": {"hand_detected": True},
                }
            )
        spans.append(
            {
                "name": "prediction",
                "duration_ms": float(prediction_time_ms),
                "metadata": base,
                "status": "error",
                "error_info": error_info,
                "output": {
                    "predicted_class": None,
                    "expected_class": None,
                    "status": "error",
                },
            }
        )
        metadata = {
            **base,
            "hand_detected": True,
            "predicted_class": None,
            "expected_class": None,
            "confirmed_gesture": None,
            "command": None,
            "status": "error",
            "error_type": error_info["exception_type"],
            "error_message": error_info["message"],
            "duration_ms": round(duration_ms, 3),
        }
        opik_tracker.record_recognition_async(
            metadata,
            spans,
            tags=["realtime", "error"],
            error_info=error_info,
        )

    def reset(self) -> None:
        """Réinitialise l'historique et réarme les commandes (ex. recalibration)."""
        self.stabilizer.reset()
        self.commander.on_hand_lost()


# ---------------------------------------------------------------------------
# Mesure du FPS
# ---------------------------------------------------------------------------
class FpsMeter:
    """Moyenne glissante du nombre d'images traitées par seconde."""

    def __init__(self, window: int = config.FPS_WINDOW) -> None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 2:
            raise ValueError("La fenêtre FPS doit être un entier supérieur ou égal à 2.")
        self.window = window
        self._timestamps: deque[float] = deque(maxlen=window)

    def tick(self, now: float | None = None) -> float:
        """Enregistre un instant (perf_counter par défaut) et retourne le FPS moyen."""
        timestamp = time.perf_counter() if now is None else float(now)
        if self._timestamps and timestamp < self._timestamps[-1]:
            raise ValueError("Les horodatages FPS doivent être croissants.")
        self._timestamps.append(timestamp)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return float(len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        """Vide l'historique des instants."""
        self._timestamps.clear()


# ---------------------------------------------------------------------------
# Interface OpenCV : panneaux et tableau de bord
# ---------------------------------------------------------------------------
def _status_panel(
    *,
    calibrated: bool,
    result: SegmentationResult | None,
    outcome: RecognitionOutcome | None,
    fps: float,
    window_size: int,
    notice: str | None = None,
) -> np.ndarray:
    lines: list[TextLine] = [TextLine("ETAT DU SYSTEME", CYAN, 0.52, 1, 6)]

    if not calibrated:
        lines.append(TextLine("Calibration requise : main hors ROI puis touche b", ORANGE, 0.62, 1, 8))
        lines.append(TextLine("Segmentation et classification desactivees avant calibration.", MUTED, 0.47, 1, 6))
    elif result is None or not result.hand_detected or outcome is None or not outcome.hand_detected:
        lines.append(TextLine("Aucune main", YELLOW, 0.80, 2, 8))
        lines.append(
            TextLine(
                "Classificateur non appele - historique reinitialise, commande rearmee.",
                MUTED,
                0.47,
                1,
                6,
            )
        )
    elif outcome.confirmed_gesture is not None:
        command = config.GESTURE_COMMANDS.get(outcome.confirmed_gesture, "?")
        lines.append(
            TextLine(
                f"Geste confirme : {outcome.confirmed_gesture} -> {command}",
                GREEN,
                0.66,
                2,
                8,
            )
        )
        lines.append(TextLine(f"Derniere prediction brute : {outcome.raw_gesture}", LIGHT, 0.48, 1, 6))
    elif outcome.stabilizer_count < window_size:
        lines.append(
            TextLine(
                f"Stabilisation en cours ({outcome.stabilizer_count}/{window_size}) - brut : {outcome.raw_gesture}",
                CYAN,
                0.58,
                1,
                8,
            )
        )
        lines.append(TextLine("Validation apres 5 predictions (au moins 3 concordantes).", MUTED, 0.47, 1, 6))
    else:
        lines.append(
            TextLine(
                f"Majorite insuffisante ({outcome.stabilizer_count}/{window_size}) - brut : {outcome.raw_gesture}",
                CYAN,
                0.58,
                1,
                8,
            )
        )
        lines.append(TextLine("Aucune classe n'atteint 3 voix sur les 5 dernieres predictions.", MUTED, 0.47, 1, 6))

    if notice:
        lines.append(TextLine(notice, YELLOW, 0.48, 1, 6))
    lines.append(
        TextLine(
            f"FPS : {fps:5.1f} | Calibration : {'OK' if calibrated else 'requise'}",
            LIGHT,
            0.52,
            1,
            6,
        )
    )
    lines.append(TextLine("b: calibrer (main retiree) | s: capture ecran | q: quitter", MUTED, 0.44, 1, 2))
    return render_text_panel(640, 180, lines, background=(28, 28, 30), padding=12)


def _command_panel(commander: GestureCommander) -> np.ndarray:
    lines: list[TextLine] = [TextLine("COMMANDES DECLENCHEES", CYAN, 0.54, 1, 8)]
    last = commander.last_event
    if last is None:
        lines.append(TextLine("Aucune commande declenchee.", MUTED, 0.64, 1, 8))
    else:
        lines.append(TextLine(f"Derniere commande : {last.command} ({last.gesture})", YELLOW, 0.72, 2, 8))
        if commander.active_gesture is not None:
            state_text = "verrouillee (retirer la main pour rearmer)"
        else:
            state_text = "prete (aucune commande active)"
        lines.append(
            TextLine(
                f"Total declenchements : {commander.total_triggers} | Commande {state_text}",
                LIGHT,
                0.47,
                1,
                6,
            )
        )
        history_text = " | ".join(f"{event.timestamp} {event.command} ({event.gesture})" for event in commander.history)
        lines.append(TextLine(f"Historique : {history_text}", MUTED, 0.43, 1, 6))

    mappings = [f"{gesture} -> {config.GESTURE_COMMANDS[gesture]}" for gesture in config.CLASSES]
    lines.append(TextLine("Correspondances : " + " | ".join(mappings[:3]), MUTED, 0.42, 1, 4))
    lines.append(TextLine("                 " + " | ".join(mappings[3:]), MUTED, 0.42, 1, 2))
    return render_text_panel(660, 220, lines, background=(28, 28, 30), padding=12)


def compose_dashboard(
    annotated_frame: np.ndarray,
    stage_panel: np.ndarray,
    status_panel: np.ndarray,
    command_panel: np.ndarray,
) -> np.ndarray:
    """Assemble le tableau de bord 1300 x 660 (webcam + étapes + statut + commandes)."""
    parts = (annotated_frame, stage_panel, status_panel, command_panel)
    names = ("image annotee", "panneau des etapes", "panneau de statut", "panneau des commandes")
    for part, name in zip(parts, names, strict=True):
        if not isinstance(part, np.ndarray) or part.ndim != 3 or part.shape[2] != 3 or part.dtype != np.uint8:
            raise ValueError(f"{name} doit être une image BGR uint8.")
    expected_shapes = {
        "image annotee": (config.FRAME_HEIGHT, config.FRAME_WIDTH),
        "panneau des etapes": (440, 660),
        "panneau de statut": (180, 640),
        "panneau des commandes": (220, 660),
    }
    for part, name in zip(parts, names, strict=True):
        if part.shape[:2] != expected_shapes[name]:
            raise ValueError(
                f"Dimensions inattendues pour {name} : {part.shape[:2]} au lieu de {expected_shapes[name]}."
            )
    left_column = np.vstack([annotated_frame, status_panel])
    right_column = np.vstack([stage_panel, command_panel])
    return np.hstack([left_column, right_column])


# ---------------------------------------------------------------------------
# Boucle temps réel
# ---------------------------------------------------------------------------
def run_application(
    model_path: str | Path,
    metadata_path: str | Path | None = None,
    *,
    camera_index: int = config.CAMERA_INDEX,
    screenshots_dir: str | Path = config.SCREENSHOTS_DIR,
    window_name: str = config.APP_WINDOW_NAME,
) -> int:
    """Ouvre la webcam et exécute la reconnaissance jusqu'à la touche ``q``."""
    model, metadata = load_model_with_metadata(model_path, metadata_path)
    stabilizer = GestureStabilizer()
    commander = GestureCommander()
    recognizer = RealtimeRecognizer(model, metadata, stabilizer=stabilizer, commander=commander)
    fps_meter = FpsMeter()

    capture = open_camera(camera_index)
    window_created = False
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        window_created = True
        background: np.ndarray | None = None
        notice: str | None = None
        notice_until = 0.0

        LOGGER.info(
            "Application démarrée : modèle %s (%s, %s caractéristiques), touches b/s/q.",
            metadata.get("model_id", "?"),
            metadata.get("feature_type", "?"),
            metadata.get("feature_dim", "?"),
        )
        print(f"Modèle chargé : {metadata.get('model_id', '?')} - {metadata.get('name', '?')}")
        print("Touches : b=calibrer (main retiree), s=capture ecran, q=quitter.")
        print("Placez la main hors de la ROI puis appuyez sur b pour calibrer l'arriere-plan.")

        while True:
            frame = read_camera_frame(capture)
            now = time.perf_counter()
            fps = fps_meter.tick(now)
            roi = extract_roi(frame)

            result: SegmentationResult | None = None
            outcome: RecognitionOutcome | None = None
            if background is None:
                annotated = draw_roi(frame, color=ORANGE)
                stage_panel = render_stage_panel(None, tile_size=220, columns=3)
            else:
                preprocessing_started = time.perf_counter()
                with opik_tracker.suppress_sync():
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
                preprocessing_time_ms = (time.perf_counter() - preprocessing_started) * 1000.0
                annotated = draw_result_on_frame(frame, result)
                if result.hand_detected and result.silhouette is not None:
                    outcome = recognizer.process(result.silhouette, preprocessing_time_ms=preprocessing_time_ms)
                else:
                    # Aucune main : moteur prévenu sans appel au classificateur.
                    outcome = recognizer.process(None, preprocessing_time_ms=preprocessing_time_ms)
                stage_panel = render_stage_panel(result, tile_size=220, columns=3)

            if notice is not None and now >= notice_until:
                notice = None

            status_panel = _status_panel(
                calibrated=background is not None,
                result=result,
                outcome=outcome,
                fps=fps,
                window_size=stabilizer.window_size,
                notice=notice,
            )
            command_panel = _command_panel(commander)
            dashboard = compose_dashboard(annotated, stage_panel, status_panel, command_panel)

            cv2.imshow(window_name, dashboard)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord(config.KEY_QUIT), 27):
                break
            if key == ord(config.KEY_CALIBRATE):
                background = calibrate_background(roi, blur_kernel=config.GAUSSIAN_KERNEL)
                recognizer.reset()
                notice = "Calibration OK : arriere-plan memorise (main retiree)."
                notice_until = time.perf_counter() + 2.5
                LOGGER.info("Arrière-plan calibré (touche b).")
            elif key == ord(config.KEY_SAVE):
                try:
                    saved_path = save_png_unique(dashboard, "app", Path(screenshots_dir))
                    notice = f"Capture ecran : {saved_path.name}"
                    notice_until = time.perf_counter() + 2.5
                    LOGGER.info("Capture d'écran enregistrée : %s", saved_path)
                except (OSError, RuntimeError, ValueError) as exc:
                    notice = f"Erreur capture : {exc}"
                    notice_until = time.perf_counter() + 2.5
                    LOGGER.error("Échec de la capture d'écran : %s", exc)

            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        capture.release()
        if window_created:
            cv2.destroyAllWindows()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reconnaissance de gestes en temps réel avec le modèle final M4 (HOG + SVM). "
            "Touches : b=calibrer, s=capture d'écran, q=quitter."
        )
    )
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX, help="Indice de webcam.")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Modèle Joblib (par défaut : models/final_model.joblib).",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Métadonnées JSON (par défaut : final_model.json ou <modele>.json).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI de l'application temps réel."""
    args = _build_parser().parse_args(argv)
    if args.metadata is not None and args.model is None:
        print("Erreur : --metadata nécessite aussi --model.", file=sys.stderr)
        return 2
    if args.model is None:
        model_path, metadata_path = config.final_model_paths()
    else:
        model_path, metadata_path = args.model, args.metadata

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        return run_application(model_path, metadata_path, camera_index=args.camera)
    except (TrainingError, CameraError, PreprocessingError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nApplication interrompue.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
