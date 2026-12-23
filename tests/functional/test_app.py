"""Tests unitaires de app.py (stabilisation 5/3, commandes, moteur, FPS, interface)."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
from conftest import make_hand_roi

import app
import config
import preprocessing as pp


class FakePredictor:
    """Faux prédicteur déterministe qui enregistre ses appels."""

    def __init__(self, predictions: list[str]) -> None:
        self._predictions = iter(predictions)
        self.calls: list[tuple[object, dict[str, object], np.ndarray]] = []

    def __call__(self, model: object, metadata: dict[str, object], silhouette: np.ndarray) -> str:
        self.calls.append((model, dict(metadata), silhouette.copy()))
        try:
            return next(self._predictions)
        except StopIteration as exc:
            raise AssertionError("Le prédicteur a été appelé plus de fois que prévu.") from exc


def _silhouette() -> np.ndarray:
    image = np.zeros((64, 64), dtype=np.uint8)
    image[10:50, 24:40] = 255
    return image


def _make_recognizer(predictions: list[str]) -> tuple[app.RealtimeRecognizer, FakePredictor, object]:
    fake = FakePredictor(predictions)
    model = object()
    metadata = {"feature_type": "hog", "classes": list(config.CLASSES)}
    recognizer = app.RealtimeRecognizer(model, metadata, predictor=fake)
    return recognizer, fake, model


# ---------------------------------------------------------------------------
# GestureStabilizer : deque de 5 + Counter, confirmation si >= 3 voix
# ---------------------------------------------------------------------------
def test_stabilizer_waits_for_five_predictions_then_confirms_majority():
    stabilizer = app.GestureStabilizer()
    assert stabilizer.window_size == config.STABILIZATION_WINDOW == 5
    assert stabilizer.min_votes == config.STABILIZATION_MIN_VOTES == 3
    assert stabilizer.sample_count == 0 and stabilizer.ready is False
    assert stabilizer.history == ()

    for index in range(4):
        assert stabilizer.update("open_hand") is None
        assert stabilizer.sample_count == index + 1
        assert stabilizer.ready is False
    assert stabilizer.update("open_hand") == "open_hand"
    assert stabilizer.ready is True
    assert stabilizer.history == ("open_hand",) * 5
    assert stabilizer.votes_for("open_hand") == 5
    assert stabilizer.votes_for("fist") == 0


def test_stabilizer_confirms_with_exactly_three_votes_out_of_five():
    stabilizer = app.GestureStabilizer()
    sequence = ["one_finger", "two_fingers", "one_finger", "two_fingers", "one_finger"]
    results = [stabilizer.update(label) for label in sequence]
    assert results == [None, None, None, None, "one_finger"]
    assert stabilizer.votes_for("one_finger") == 3
    assert stabilizer.votes_for("two_fingers") == 2


def test_stabilizer_returns_none_without_majority_and_slides_window():
    stabilizer = app.GestureStabilizer()
    sequence = ["fist", "fist", "open_hand", "open_hand", "thumbs_up", "thumbs_up", "thumbs_up"]
    results = [stabilizer.update(label) for label in sequence]
    # 2/2/1 : aucune classe n'atteint 3 voix -> pas de confirmation
    assert results[:5] == [None, None, None, None, None]
    # après glissement : [fist, open_hand, open_hand, thumbs_up, thumbs_up] -> 2/2/1
    assert results[5] is None
    # puis [open_hand, open_hand, thumbs_up, thumbs_up, thumbs_up] -> thumbs_up (3)
    assert results[6] == "thumbs_up"
    assert stabilizer.history == ("open_hand", "open_hand", "thumbs_up", "thumbs_up", "thumbs_up")


def test_stabilizer_reset_clears_history_and_keeps_configuration():
    stabilizer = app.GestureStabilizer()
    for _ in range(5):
        stabilizer.update("fist")
    assert stabilizer.ready is True and stabilizer.sample_count == 5
    stabilizer.reset()
    assert stabilizer.history == () and stabilizer.sample_count == 0 and stabilizer.ready is False
    assert stabilizer.update("fist") is None  # il faut à nouveau 5 prédictions


def test_stabilizer_validates_parameters():
    with pytest.raises(ValueError):
        app.GestureStabilizer(window_size=0)
    with pytest.raises(ValueError):
        app.GestureStabilizer(window_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        app.GestureStabilizer(min_votes=0)
    with pytest.raises(ValueError):
        app.GestureStabilizer(window_size=5, min_votes=6)
    custom = app.GestureStabilizer(window_size=3, min_votes=2)
    assert [custom.update("fist"), custom.update("fist"), custom.update("open_hand")] == [None, None, "fist"]


# ---------------------------------------------------------------------------
# GestureCommander : déclenchement unique puis réarmement
# ---------------------------------------------------------------------------
def test_commander_triggers_once_per_gesture_and_rearms_after_hand_loss():
    fixed_clock = lambda: datetime(2026, 1, 2, 3, 4, 5)  # noqa: E731
    commander = app.GestureCommander(clock=fixed_clock)
    assert commander.active_gesture is None
    assert commander.last_event is None
    assert commander.history == ()
    assert commander.total_triggers == 0
    # stabilisation en cours : None est ignoré
    assert commander.on_confirmed_gesture(None) is None
    assert commander.total_triggers == 0

    first = commander.on_confirmed_gesture("one_finger")
    assert first == app.CommandEvent("one_finger", "Sélectionner", "03:04:05")
    assert commander.active_gesture == "one_finger"
    assert commander.last_event == first
    assert commander.total_triggers == 1
    # même geste confirmé à nouveau : aucun nouveau déclenchement
    assert commander.on_confirmed_gesture("one_finger") is None
    assert commander.on_confirmed_gesture("one_finger") is None
    assert commander.total_triggers == 1

    # un geste différent déclenche sa propre commande
    second = commander.on_confirmed_gesture("open_hand")
    assert second is not None and second.command == "Lecture"
    assert commander.total_triggers == 2
    assert commander.active_gesture == "open_hand"

    # retrait de la main : réarmement, historique et dernière commande conservés
    commander.on_hand_lost()
    assert commander.active_gesture is None
    assert commander.last_event == second
    assert commander.total_triggers == 2
    # après retrait, le même geste peut redéclencher sa commande
    third = commander.on_confirmed_gesture("one_finger")
    assert third is not None and third.command == "Sélectionner"
    assert commander.total_triggers == 3
    # réarmement explicite puis nouveau déclenchement
    commander.rearm()
    fourth = commander.on_confirmed_gesture("open_hand")
    assert fourth is not None and fourth.command == "Lecture"
    assert commander.total_triggers == 4
    assert [event.gesture for event in commander.history] == ["open_hand", "one_finger", "open_hand"]


def test_commander_default_mapping_matches_config_and_history_size():
    commander = app.GestureCommander(history_size=2, clock=lambda: datetime(2026, 5, 6, 7, 8, 9))
    expected_order = ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"]
    for gesture in expected_order:
        commander.rearm()
        event = commander.on_confirmed_gesture(gesture)
        assert event is not None
        assert event.command == config.GESTURE_COMMANDS[gesture]
        assert event.timestamp == "07:08:09"
    assert [event.gesture for event in commander.history] == ["open_hand", "thumbs_up"]
    assert commander.total_triggers == 5
    assert len(commander.history) == 2

    default_commander = app.GestureCommander()
    for gesture in expected_order:
        default_commander.rearm()
        event = default_commander.on_confirmed_gesture(gesture)
        assert event is not None and event.command == config.GESTURE_COMMANDS[gesture]


def test_commander_validates_inputs():
    with pytest.raises(ValueError):
        app.GestureCommander(history_size=0)
    commander = app.GestureCommander()
    with pytest.raises(ValueError):
        commander.on_confirmed_gesture("geste_inconnu")


# ---------------------------------------------------------------------------
# RealtimeRecognizer : aucune classification sans main, commandes uniques
# ---------------------------------------------------------------------------
def test_recognizer_confirms_on_fifth_prediction_and_fires_command_once():
    recognizer, fake, model = _make_recognizer(["two_fingers"] * 7)
    silhouette = _silhouette()

    for index in range(4):
        outcome = recognizer.process(silhouette)
        assert outcome.hand_detected is True
        assert outcome.raw_gesture == "two_fingers"
        assert outcome.confirmed_gesture is None
        assert outcome.command_event is None
        assert outcome.stabilizer_count == index + 1
        assert outcome.stabilizer_window == 5

    confirmed = recognizer.process(silhouette)
    assert confirmed.confirmed_gesture == "two_fingers"
    assert confirmed.command_event is not None
    assert confirmed.command_event.command == "Suivant"
    assert confirmed.command_event.gesture == "two_fingers"
    assert confirmed.stabilizer_count == 5
    assert len(fake.calls) == 5
    # le prédicteur reçoit bien le modèle, les métadonnées et la silhouette
    assert fake.calls[0][0] is model and fake.calls[0][1] == {"feature_type": "hog", "classes": list(config.CLASSES)}
    assert np.array_equal(fake.calls[0][2], silhouette)

    # prédictions suivantes : le geste reste confirmé mais la commande n'est plus déclenchée
    for _ in range(2):
        extra = recognizer.process(silhouette)
        assert extra.confirmed_gesture == "two_fingers"
        assert extra.command_event is None
    assert len(fake.calls) == 7
    assert recognizer.commander.total_triggers == 1


def test_recognizer_no_hand_never_calls_predictor_and_resets_history():
    recognizer, fake, _ = _make_recognizer(["open_hand"] * 3 + ["open_hand"] * 5)
    silhouette = _silhouette()
    for _ in range(3):
        outcome = recognizer.process(silhouette)
        assert outcome.confirmed_gesture is None
    assert len(fake.calls) == 3 and recognizer.stabilizer.sample_count == 3

    lost = recognizer.process(None)
    assert lost.hand_detected is False
    assert lost.raw_gesture is None and lost.confirmed_gesture is None and lost.command_event is None
    assert lost.stabilizer_count == 0 and lost.stabilizer_window == 5
    assert len(fake.calls) == 3  # aucun appel au classificateur sans main
    assert recognizer.stabilizer.history == ()
    assert recognizer.commander.active_gesture is None
    assert recognizer.commander.total_triggers == 0

    # après le retrait, il faut de nouveau 5 prédictions pour confirmer
    for _ in range(4):
        assert recognizer.process(silhouette).confirmed_gesture is None
        assert recognizer.commander.total_triggers == 0
    final = recognizer.process(silhouette)
    assert final.confirmed_gesture == "open_hand"
    assert final.command_event is not None and final.command_event.command == "Lecture"
    assert recognizer.commander.total_triggers == 1
    assert len(fake.calls) == 8


def test_recognizer_hand_loss_rearms_same_gesture_for_new_trigger():
    recognizer, fake, _ = _make_recognizer(["open_hand"] * 12)
    silhouette = _silhouette()
    for _ in range(5):
        outcome = recognizer.process(silhouette)
    assert outcome.command_event is not None and recognizer.commander.total_triggers == 1

    # même sans retrait de main, les prédictions suivantes ne redéclenchent rien
    for _ in range(2):
        assert recognizer.process(silhouette).command_event is None
    assert recognizer.commander.total_triggers == 1

    # retrait de la main -> commande réarmée
    assert recognizer.process(None).hand_detected is False
    assert recognizer.commander.active_gesture is None
    assert recognizer.commander.last_event is not None  # conservé pour l'affichage

    # nouvelle apparition du même geste : nouvelle confirmation et nouveau déclenchement
    for _ in range(4):
        assert recognizer.process(silhouette).command_event is None
    re_triggered = recognizer.process(silhouette)
    assert re_triggered.confirmed_gesture == "open_hand"
    assert re_triggered.command_event is not None and re_triggered.command_event.command == "Lecture"
    assert recognizer.commander.total_triggers == 2
    assert len(fake.calls) == 12


def test_recognizer_different_gesture_triggers_its_own_command_without_hand_loss():
    predictions = ["fist"] * 5 + ["one_finger"] * 5
    recognizer, fake, _ = _make_recognizer(predictions)
    silhouette = _silhouette()
    events = []
    for _ in range(10):
        outcome = recognizer.process(silhouette)
        if outcome.command_event is not None:
            events.append(outcome.command_event)
    assert [(event.gesture, event.command) for event in events] == [
        ("fist", "Pause"),
        ("one_finger", "Sélectionner"),
    ]
    assert recognizer.commander.total_triggers == 2
    assert len(fake.calls) == 10


def test_recognizer_without_majority_confirms_nothing():
    recognizer, fake, _ = _make_recognizer(["fist", "fist", "open_hand", "open_hand", "thumbs_up"])
    silhouette = _silhouette()
    outcomes = [recognizer.process(silhouette) for _ in range(5)]
    assert [outcome.confirmed_gesture for outcome in outcomes] == [None] * 5
    assert all(outcome.command_event is None for outcome in outcomes)
    assert outcomes[-1].raw_gesture == "thumbs_up"
    assert outcomes[-1].stabilizer_count == 5
    assert recognizer.commander.total_triggers == 0
    assert len(fake.calls) == 5


def test_recognizer_reset_clears_history_and_rearms_command():
    recognizer, _, _ = _make_recognizer(["open_hand"] * 10)
    silhouette = _silhouette()
    for _ in range(5):
        recognizer.process(silhouette)
    assert recognizer.commander.total_triggers == 1
    assert recognizer.stabilizer.sample_count == 5

    recognizer.reset()
    assert recognizer.stabilizer.history == ()
    assert recognizer.commander.active_gesture is None
    assert recognizer.commander.last_event is not None and recognizer.commander.last_event.command == "Lecture"
    assert recognizer.process(silhouette).confirmed_gesture is None
    for _ in range(4):
        final = recognizer.process(silhouette)
    assert final.confirmed_gesture == "open_hand"
    assert final.command_event is not None
    assert recognizer.commander.total_triggers == 2


def test_recognizer_rejects_unknown_prediction_or_incomplete_metadata():
    recognizer, _, _ = _make_recognizer(["geste_inconnu"])
    with pytest.raises(ValueError, match="hors des classes"):
        recognizer.process(_silhouette())
    assert recognizer.stabilizer.sample_count == 0  # rien n'a été ajouté à l'historique

    with pytest.raises(ValueError):
        app.RealtimeRecognizer(object(), {"feature_type": "hog"})
    with pytest.raises(ValueError):
        app.RealtimeRecognizer(object(), {"classes": list(config.CLASSES)})


# ---------------------------------------------------------------------------
# FpsMeter
# ---------------------------------------------------------------------------
def test_fps_meter_sliding_window_and_reset():
    meter = app.FpsMeter(window=4)
    assert meter.tick(0.0) == 0.0
    assert meter.tick(0.5) == pytest.approx(2.0)
    assert meter.tick(1.0) == pytest.approx(2.0)
    assert meter.tick(1.5) == pytest.approx(2.0)
    # la fenêtre glisse : [0.5, 1.0, 1.5, 2.5] -> 3 intervalles / 2.0 s
    assert meter.tick(2.5) == pytest.approx(1.5)
    meter.reset()
    assert meter.tick(10.0) == 0.0


def test_fps_meter_rejects_invalid_window_and_time_regression():
    with pytest.raises(ValueError):
        app.FpsMeter(window=1)
    with pytest.raises(ValueError):
        app.FpsMeter(window=True)  # type: ignore[arg-type]
    meter = app.FpsMeter(window=5)
    meter.tick(2.0)
    with pytest.raises(ValueError):
        meter.tick(1.5)  # horodatage antérieur refusé
    assert meter.tick(2.0) == 0.0  # même instant : pas de régression, FPS nul
    assert meter.tick(2.5) == pytest.approx(4.0)  # (3 - 1) intervalles / 0.5 s


# ---------------------------------------------------------------------------
# Panneaux OpenCV et tableau de bord
# ---------------------------------------------------------------------------
def _outcome(**overrides: object) -> app.RecognitionOutcome:
    defaults: dict[str, object] = {
        "hand_detected": True,
        "raw_gesture": "fist",
        "confirmed_gesture": None,
        "command_event": None,
        "stabilizer_count": 2,
        "stabilizer_window": 5,
    }
    defaults.update(overrides)
    return app.RecognitionOutcome(**defaults)  # type: ignore[arg-type]


def test_status_panel_shapes_and_distinct_system_states(calibrated_background, empty_roi):
    result_with_hand = pp.process_roi(make_hand_roi("open_hand"), calibrated_background)
    no_hand_result = pp.process_roi(empty_roi, calibrated_background)

    uncalibrated = app._status_panel(calibrated=False, result=None, outcome=None, fps=0.0, window_size=5)
    no_hand = app._status_panel(
        calibrated=True,
        result=no_hand_result,
        outcome=_outcome(hand_detected=False, raw_gesture=None),
        fps=12.0,
        window_size=5,
    )
    stabilizing = app._status_panel(
        calibrated=True,
        result=result_with_hand,
        outcome=_outcome(stabilizer_count=3),
        fps=18.0,
        window_size=5,
    )
    confirmed_outcome = _outcome(
        raw_gesture="one_finger",
        confirmed_gesture="one_finger",
        stabilizer_count=5,
        command_event=app.CommandEvent("one_finger", "Sélectionner", "10:00:00"),
    )
    confirmed = app._status_panel(
        calibrated=True,
        result=result_with_hand,
        outcome=confirmed_outcome,
        fps=20.0,
        window_size=5,
        notice="Calibration OK",
    )
    no_majority = app._status_panel(
        calibrated=True, result=result_with_hand, outcome=_outcome(stabilizer_count=5), fps=20.0, window_size=5
    )

    for panel in (uncalibrated, no_hand, stabilizing, confirmed, no_majority):
        assert panel.shape == (180, 640, 3)
        assert panel.dtype == np.uint8
    panels = [uncalibrated, no_hand, stabilizing, confirmed, no_majority]
    for index, first in enumerate(panels):
        for second in panels[index + 1 :]:
            assert not np.array_equal(first, second)


def test_command_panel_reflects_commander_state():
    commander = app.GestureCommander(clock=lambda: datetime(2026, 3, 4, 5, 6, 7))
    initial = app._command_panel(commander)
    assert initial.shape == (220, 660, 3) and initial.dtype == np.uint8

    commander.on_confirmed_gesture("thumbs_up")
    locked = app._command_panel(commander)
    assert locked.shape == (220, 660, 3)
    assert not np.array_equal(initial, locked)

    commander.on_hand_lost()
    rearmed = app._command_panel(commander)
    assert rearmed.shape == (220, 660, 3)
    assert not np.array_equal(locked, rearmed)
    assert not np.array_equal(initial, rearmed)


def test_compose_dashboard_layout_and_validation():
    annotated = np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), 55, dtype=np.uint8)
    stage = pp.render_stage_panel(None, tile_size=220, columns=3)
    status = app._status_panel(calibrated=False, result=None, outcome=None, fps=0.0, window_size=5)
    commands = app._command_panel(app.GestureCommander())

    dashboard = app.compose_dashboard(annotated, stage, status, commands)

    assert dashboard.shape == (660, 1300, 3) and dashboard.dtype == np.uint8
    assert np.array_equal(dashboard[:480, :640], annotated)
    assert np.array_equal(dashboard[480:660, :640], status)
    assert np.array_equal(dashboard[:440, 640:], stage)
    assert np.array_equal(dashboard[440:660, 640:], commands)

    with pytest.raises(ValueError):
        app.compose_dashboard(annotated[:100], stage, status, commands)
    with pytest.raises(ValueError):
        app.compose_dashboard(annotated, stage[:100], status, commands)
    with pytest.raises(ValueError):
        app.compose_dashboard(annotated.astype(np.float32), stage, status, commands)
    with pytest.raises(ValueError):
        app.compose_dashboard("pas une image", stage, status, commands)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# CLI et absence de modèle / webcam
# ---------------------------------------------------------------------------
def test_app_cli_reports_missing_model_before_opening_camera(tmp_path, capsys):
    assert app.main(["--metadata", str(tmp_path / "final_model.json")]) == 2
    assert "--model" in capsys.readouterr().err

    missing_model = tmp_path / "final_model.joblib"
    assert app.main(["--model", str(missing_model)]) == 1
    captured = capsys.readouterr()
    assert "Erreur" in captured.err and "introuvable" in captured.err


def test_run_application_raises_clear_error_when_model_missing(tmp_path):
    with pytest.raises(app.TrainingError, match="introuvable"):
        app.run_application(tmp_path / "absent.joblib")


pytestmark = pytest.mark.functional
