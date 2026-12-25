import math
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_home.attention import perception
from reachy_home.attention.settings import AttentionSettings
from reachy_home.attention.perception import LOOK_BELOW_RAD, DetectionStream, sound_yaw, sightings_in


K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
D = np.zeros(5)


def answer(*detections: dict) -> dict:
    """Return a detect-service answer for a 640x480 frame."""
    return {"image": {"width": 640, "height": 480}, "detections": list(detections)}


def detection(box: tuple[float, float, float, float], keypoints: list | None = None, **extra: object) -> dict:
    """Return a person detection with an optional pose."""
    found = {"label": "person", "confidence": 0.9, "box": dict(zip(("x1", "y1", "x2", "y2"), box)), **extra}
    if keypoints is not None:
        found["keypoints"] = keypoints
    return found


def test_without_a_detect_service_no_frame_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default settings follow people but name no service: the stream says so and never connects."""
    connect = MagicMock()
    monkeypatch.setattr(perception, "connect", connect)
    stream = DetectionStream(MagicMock(), AttentionSettings, MagicMock())

    stream.start()
    deadline = time.monotonic() + 2.0
    while stream.state == "off" and time.monotonic() < deadline:
        time.sleep(0.01)
    stream.stop()

    assert stream.state == "not configured"
    connect.assert_not_called()


def test_a_person_left_of_center_is_to_the_left_and_seen_from_the_turned_head() -> None:
    """Directions are in the world frame: a person left in the image of a head turned 30° is further left."""
    head = create_head_pose(yaw=30.0, degrees=True)

    (seen,) = sightings_in(answer(detection((100, 100, 200, 400), track_id=7)), K, D, head)

    assert seen.person.yaw > math.radians(30.0)
    assert seen.person.track_id == 7
    assert seen.person.frame_x > 0.5  # near the left edge
    assert not seen.from_face


def test_a_recognised_face_names_the_person_and_an_unrecognised_one_does_not() -> None:
    """The detect service's identity rides along with each person; no identity, or no match, leaves the name empty."""
    named = detection((0, 0, 10, 10), identity={"name": "Alex", "score": 0.71})
    unmatched = detection((20, 0, 30, 10), identity={"name": None, "score": 0.2})
    unknown = detection((40, 0, 50, 10))

    seen = sightings_in(answer(named, unmatched, unknown), K, D, np.eye(4))

    assert [(s.person.name, s.person.name_score) for s in seen] == [("Alex", 0.71), (None, 0.2), (None, None)]


def test_the_face_keypoints_set_where_to_look() -> None:
    """With pose keypoints, the gaze aims at the face, a little below the eyes; low-confidence points are ignored."""
    nose, eye_left, eye_right = [320.0, 240.0, 0.9], [330.0, 240.0, 0.9], [310.0, 240.0, 0.9]
    hidden = [0.0, 0.0, 0.1]
    pose = [nose, eye_left, eye_right, hidden, hidden] + [[0.0, 0.0, 0.0]] * 12

    (seen,) = sightings_in(answer(detection((0, 0, 640, 480), pose)), K, D, np.eye(4))

    assert seen.from_face
    assert seen.aim == pytest.approx((320.0, 240.0))
    assert seen.person.yaw == pytest.approx(0.0, abs=1e-6)
    assert seen.person.pitch == pytest.approx(LOOK_BELOW_RAD, abs=1e-3)


def test_other_labels_are_ignored_and_weak_people_keep_their_confidence() -> None:
    """Only people are reported; weak ones stay, with their confidence, for the stream to filter and the page to show."""
    weak = detection((0, 0, 10, 10), confidence=0.2)
    dog = {**detection((0, 0, 10, 10)), "label": "dog"}

    (seen,) = sightings_in(answer(weak, dog), K, D, np.eye(4))

    assert seen.confidence == pytest.approx(0.2)


def test_sound_directions_follow_the_head() -> None:
    """The mic array reads 0 to the left, π/2 ahead, π to the right, relative to where the head points."""
    head = create_head_pose(yaw=20.0, degrees=True)

    assert sound_yaw(math.pi / 2, head) == pytest.approx(math.radians(20.0))
    assert sound_yaw(0.0, head) == pytest.approx(math.radians(110.0))
    assert sound_yaw(math.pi, np.eye(4)) == pytest.approx(-math.pi / 2)
