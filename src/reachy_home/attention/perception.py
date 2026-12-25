"""What the robot sees and hears, as world directions: people from the detect service, sounds from the mic array."""

import json
import math
import time
import logging
import threading
from typing import Any
from dataclasses import dataclass
from urllib.parse import urlencode
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from websockets.sync.client import connect

from reachy_mini import ReachyMini
from reachy_mini.vision.look_at import DEFAULT_HEAD_TO_CAMERA_TRANSFORM
from reachy_mini.media.camera_utils import undistort_points
from reachy_home.attention.focus import Person
from reachy_home.attention.settings import AttentionSettings


logger = logging.getLogger(__name__)

# COCO pose keypoints 0-4: nose, eyes and ears. Their mean is where the face is.
_FACE_KEYPOINTS = slice(0, 5)
_KEYPOINT_MIN_CONFIDENCE = 0.5
# Without a visible face keypoint, the face is taken to be this far down the person's box.
_HEAD_IN_BOX = 0.12
# Look a little below the eyes: it feels better than straight into them and points the mics at the mouth.
LOOK_BELOW_RAD = math.radians(8.0)
_RECONNECT_BACKOFF_S = (2.0, 30.0)


def yaw_of(pose: NDArray[np.float64]) -> float:
    """Return a pose's world yaw, left-positive."""
    return math.atan2(pose[1, 0], pose[0, 0])


def pixel_direction(
    u: float, v: float, K: NDArray[np.float64], D: NDArray[np.float64], head_pose: NDArray[np.float64]
) -> tuple[float, float]:
    """Return the world (yaw, pitch) of an image pixel, seen from ``head_pose``; pitch is down-positive."""
    x_n, y_n = undistort_points(u, v, K, D)
    ray = (head_pose @ DEFAULT_HEAD_TO_CAMERA_TRANSFORM)[:3, :3] @ np.array([x_n, y_n, 1.0])
    return math.atan2(ray[1], ray[0]), math.atan2(-ray[2], math.hypot(ray[0], ray[1]))


@dataclass(frozen=True)
class Sighting:
    """One person detection: the person to look at, and what the detector saw, in image pixels."""

    person: Person
    confidence: float
    box: dict[str, float]
    # The pixel looked at, and whether it came from face keypoints (else from the top of the box).
    aim: tuple[float, float]
    from_face: bool


def sightings_in(
    response: dict[str, Any], K: NDArray[np.float64], D: NDArray[np.float64], head_pose: NDArray[np.float64]
) -> list[Sighting]:
    """Return every person in one detect-service answer, each with the direction of their face."""
    width = float(response["image"]["width"])
    sightings = []
    for detection in response["detections"]:
        if detection["label"] != "person":
            continue
        box = detection["box"]
        face = [(x, y) for x, y, c in detection.get("keypoints", [])[_FACE_KEYPOINTS] if c >= _KEYPOINT_MIN_CONFIDENCE]
        if face:
            u, v = float(np.mean([x for x, _ in face])), float(np.mean([y for _, y in face]))
        else:
            u, v = (box["x1"] + box["x2"]) / 2, box["y1"] + _HEAD_IN_BOX * (box["y2"] - box["y1"])
        yaw, pitch = pixel_direction(u, v, K, D, head_pose)
        identity = detection.get("identity") or {}
        person = Person(
            yaw,
            pitch + LOOK_BELOW_RAD,
            detection.get("track_id"),
            1.0 - 2.0 * u / width,
            identity.get("name"),
            identity.get("score"),
        )
        sightings.append(Sighting(person, float(detection["confidence"]), box, (u, v), bool(face)))
    return sightings


@dataclass(frozen=True)
class DetectionView:
    """The last frame sent to the detect service and what it found in it, for diagnostics."""

    jpeg: bytes
    width: int
    height: int
    sightings: list[Sighting]
    at: float


def sound_yaw(doa_angle: float, head_pose: NDArray[np.float64]) -> float:
    """Return the world yaw of a mic-array reading (0 left, π/2 ahead, π right, relative to the head)."""
    return yaw_of(head_pose) + math.pi / 2 - doa_angle


class DetectionStream:
    """Stream camera frames to the detect service and hand each answer's people to ``on_people``.

    One request at a time over a WebSocket: the service tracks people across a connection (stable
    ``track_id``s) and answers the latest frame, so a slow link never builds up lag.
    """

    def __init__(
        self,
        robot: ReachyMini,
        settings: Callable[[], AttentionSettings],
        on_people: Callable[[list[Person]], None],
    ) -> None:
        """Read frames from ``robot`` with the current ``settings()``."""
        self._robot = robot
        self._settings = settings
        self._on_people = on_people
        self._stop = threading.Event()
        self._restart = threading.Event()
        self._thread: threading.Thread | None = None
        self.state = "off"
        self.last_error: str | None = None
        self.view: DetectionView | None = None
        self.frames = 0
        self.fps = 0.0
        self.round_trip_ms: float | None = None
        self.server_ms: float | None = None

    def start(self) -> None:
        """Start streaming in a background thread."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="attention-detect")
        self._thread.start()

    def stop(self) -> None:
        """Stop streaming and wait for the thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def restart(self) -> None:
        """Reconnect with the current settings."""
        self._restart.set()

    def _run(self) -> None:
        backoff = _RECONNECT_BACKOFF_S[0]
        while not self._stop.is_set():
            settings = self._settings()
            camera = self._robot.media.camera
            if not settings.tracking_enabled or camera is None or not settings.detect_url:
                if camera is None:
                    self.state = "no camera"
                else:
                    self.state = "not configured" if settings.tracking_enabled else "off"
                self._stop.wait(0.5)
                continue
            self._restart.clear()
            query = urlencode({"model": settings.detect_model, "classes": "person", "identify": 1})
            try:
                with connect(f"{settings.detect_url}?{query}", open_timeout=5.0, max_size=2**20) as socket:
                    logger.info("Connected to the detect service at %s", settings.detect_url)
                    self.state, backoff = "connected", _RECONNECT_BACKOFF_S[0]
                    self._stream(socket, settings)
            except Exception as e:
                if self.state != "unreachable":
                    logger.warning("Detect service unavailable (%s); retrying", e)
                self.state, self.last_error = "unreachable", str(e)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, _RECONNECT_BACKOFF_S[1])

    def _stream(self, socket: Any, settings: AttentionSettings) -> None:
        """Send one frame, read its answer, at most ``detect_fps`` times a second, until settings change."""
        period = 1.0 / settings.detect_fps
        media = self._robot.media
        while not (self._stop.is_set() or self._restart.is_set()):
            started_at = time.monotonic()
            head_pose = self._robot.get_current_head_pose()
            frame = media.get_frame_jpeg()
            camera = media.camera
            if frame is None or camera is None or camera.K is None or camera.D is None:
                self._stop.wait(period)
                continue
            sent_at = time.monotonic()
            socket.send(frame)
            response = json.loads(socket.recv(timeout=5.0))
            if "error" in response:
                raise RuntimeError(response["error"])
            sightings = sightings_in(response, camera.K, camera.D, head_pose)
            self._on_people([sight.person for sight in sightings if sight.confidence >= settings.min_confidence])
            answered_at = time.monotonic()
            if self.view is not None and answered_at > self.view.at:
                self.fps += 0.2 * (1.0 / (answered_at - self.view.at) - self.fps)
            self.round_trip_ms = 1000.0 * (answered_at - sent_at)
            self.server_ms = response.get("timing_ms", {}).get("total")
            image = response["image"]
            self.view = DetectionView(frame, image["width"], image["height"], sightings, answered_at)
            self.frames += 1
            self._stop.wait(max(0.0, period - (time.monotonic() - started_at)))
