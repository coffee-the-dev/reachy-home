import math
import time
from unittest.mock import MagicMock
from collections.abc import Callable

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import reachy_home.attention.controller as controller_mod
from reachy_home.activity_log import activity
from reachy_home.attention.focus import Person
from reachy_home.attention_routes import register_attention_methods
from reachy_home.attention.settings import AttentionSettings
from reachy_home.attention.controller import AttentionController
from reachy_home.attention.perception import Sighting, DetectionView


def _robot(doa: tuple[float, bool] | None) -> MagicMock:
    """Return a robot whose mic array keeps reading ``doa`` and whose head looks straight ahead."""
    robot = MagicMock()
    robot.media.get_DoA.return_value = doa
    robot.get_current_head_pose.return_value = np.eye(4)
    return robot


def _movement(speaking: bool = False, playing_move: bool = False, listening: bool = True) -> MagicMock:
    movement = MagicMock()
    movement.is_speaking.return_value = speaking
    movement.is_playing_move.return_value = playing_move
    movement.is_listening.return_value = listening
    movement.gaze_state.return_value = (0.0, 0.0, 0.0)
    return movement


def _run_until(controller: AttentionController, done: Callable[[dict], bool], timeout: float = 2.0) -> dict:
    """Run the controller until ``done(debug())`` or the timeout, and return the last debug state."""
    controller.start()
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not done(controller.debug()):
            time.sleep(0.02)
        return controller.debug()
    finally:
        controller.stop()


# Following people is off so the tests never reach the detect service.
SETTINGS = AttentionSettings(tracking_enabled=False)


def test_speech_to_the_left_turns_the_robot_and_shows_up_in_the_diagnostics() -> None:
    """Speech placed by the mic array switches to the sound mode, and the page sees the reading, decision and event."""
    started = time.time()
    controller = AttentionController(_robot((0.0, True)), _movement(speaking=False), SETTINGS)

    state = _run_until(controller, lambda state: state["mode"] == "sound")

    assert state["mode"] == "sound"
    assert state["focus"]["target_yaw_deg"] == pytest.approx(90.0)
    assert state["sound"]["doa"]["speech"] is True
    assert state["sound"]["last"]["trigger"] == "speech"
    assert [event["kind"] for event in activity.recent() if event["at"] >= started][:2] == ["sound", "mode"]


def test_the_robots_own_voice_is_heard_but_not_followed() -> None:
    """While the robot speaks, the reading is shown with the reason it was ignored, and the gaze stays put."""
    controller = AttentionController(_robot((0.0, True)), _movement(speaking=True), SETTINGS)

    state = _run_until(controller, lambda state: "own voice" in state["sound"]["status"])

    assert "own voice" in state["sound"]["status"]
    assert state["mode"] == "rest"
    assert state["sound"]["last"] is None


def test_sounds_while_the_robot_moves_are_ignored_as_its_own_noise() -> None:
    """A move playing (and its motor noise and sounds) never turns the robot: that is how it would spin itself."""
    controller = AttentionController(_robot((0.0, True)), _movement(playing_move=True), SETTINGS)

    state = _run_until(controller, lambda state: "own motion" in state["sound"]["status"])

    assert "own motion" in state["sound"]["status"]
    assert state["robot_moving"] is True
    assert state["mode"] == "rest"


def test_speech_flagged_only_by_the_mic_array_is_not_followed() -> None:
    """In a quiet room the array flags its own noise as speech; without the voice detector agreeing, nothing turns."""
    controller = AttentionController(_robot((0.0, True)), _movement(listening=False), SETTINGS)

    state = _run_until(controller, lambda state: "voice detector" in state["sound"]["status"])

    assert "voice detector" in state["sound"]["status"]
    assert state["mode"] == "rest"
    assert state["sound"]["last"] is None


def test_a_thrashing_body_trips_the_guard_and_holds_still(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever drives it, a body swinging wildly is stopped: attention holds the gaze and logs why."""
    monkeypatch.setattr(controller_mod, "_HOME_TIMEOUT_S", 0.0)  # it swings forever, so it never comes home
    movement = _movement()
    swing = iter(range(10**6))
    movement.gaze_state.side_effect = lambda: (0.0, 0.0, 1.5 if next(swing) % 2 else -1.5)
    started = time.time()
    controller = AttentionController(_robot(None), movement, SETTINGS)

    state = _run_until(controller, lambda state: state["mode"] == "holding")

    assert state["mode"] == "holding"
    assert any(event["kind"] == "guard" for event in activity.recent() if event["at"] >= started)
    assert state["focus"]["mode_ends_in_s"] > 0


def test_stopping_waits_for_the_gaze_to_come_home() -> None:
    """Stop hands the gaze back and returns once it is home, so nothing faster finishes the turn after the app."""
    movement = _movement()
    poses = iter([(1.0, 0.0, 1.0), (0.5, 0.0, 0.6), (0.1, 0.0, 0.2), (0.0, 0.0, 0.0)])
    movement.gaze_state.side_effect = lambda: next(poses, (0.0, 0.0, 0.0))
    controller = AttentionController(_robot(None), movement, SETTINGS)

    controller.stop()

    movement.set_gaze.assert_called_with(None)
    assert next(poses, None) is None


def test_the_followed_person_is_named_once_recognised_and_shown_in_the_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recognised face reaches ``on_face`` and the debug people list; an unnamed one does not."""
    monkeypatch.setattr(controller_mod, "DetectionStream", MagicMock())  # no detect service in tests
    controller = AttentionController(_robot(None), _movement(), AttentionSettings(tracking_enabled=True))
    named = []
    controller.on_face = named.append
    controller._detection.view = DetectionView(
        b"",
        640,
        480,
        [Sighting(Person(0.0, 0.0, 1, 0.0, "Alex", 0.7), 0.9, {}, (0.0, 0.0), True)],
        time.monotonic(),
    )

    controller._receive_people([Person(0.0, 0.0, 1, 0.0)])
    _run_until(controller, lambda state: state["mode"] == "tracking")
    assert named == []

    controller._receive_people([Person(0.0, 0.0, 1, 0.0, "Alex", 0.7)])
    state = _run_until(controller, lambda _state: bool(named))

    assert named[0] == "Alex"
    assert (state["detector"]["people"][0]["name"], state["detector"]["people"][0]["name_score"]) == ("Alex", 0.7)


def test_a_requested_look_wins_over_the_face_being_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Asked to look somewhere, attention holds there even while the face it followed stays in view."""
    monkeypatch.setattr(controller_mod, "DetectionStream", MagicMock())  # no detect service in tests
    started = time.time()
    controller = AttentionController(_robot(None), _movement(), AttentionSettings(tracking_enabled=True))
    controller._receive_people([Person(0.0, 0.0, 1, 0.0)])
    _run_until(controller, lambda state: state["mode"] == "tracking")

    controller.look(1.0, 0.2, 5.0)
    controller.start()
    try:
        for _ in range(10):
            controller._receive_people([Person(0.0, 0.0, 1, 0.0)])
            time.sleep(0.03)
        state = controller.debug()
    finally:
        controller.stop()

    assert state["mode"] == "holding"
    assert state["focus"]["target_yaw_deg"] == pytest.approx(math.degrees(1.0))
    assert any("where asked to look" in event["text"] for event in activity.recent() if event["at"] >= started)


def test_the_latest_frame_is_the_detect_streams_while_fresh_so_readers_do_not_race_it() -> None:
    """The camera gives each frame to one reader: a fresh detection frame is reused, a stale one means a new capture."""
    robot = _robot(None)
    robot.media.get_frame_jpeg.return_value = b"captured"
    controller = AttentionController(robot, _movement(), SETTINGS)
    controller._detection.view = DetectionView(b"detected", 640, 480, [], time.monotonic())

    assert controller.latest_frame() == b"detected"
    robot.media.get_frame_jpeg.assert_not_called()

    controller._detection.view = DetectionView(b"detected", 640, 480, [], time.monotonic() - 5.0)
    assert controller.latest_frame() == b"captured"


def test_the_frame_endpoint_serves_the_last_detected_frame() -> None:
    """The diagnostics frame is the JPEG last sent to the detect service, or no content before the first."""
    attention = MagicMock()
    attention.last_view.return_value = None
    app = FastAPI()
    register_attention_methods(MagicMock(), attention, MagicMock(), app=app)
    client = TestClient(app)

    assert client.get("/api/attention/frame.jpg").status_code == 204

    attention.last_view.return_value = DetectionView(b"\xff\xd8jpeg", 640, 480, [], 0.0)
    response = client.get("/api/attention/frame.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == b"\xff\xd8jpeg"
