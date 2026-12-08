"""Runs attention: gathers what the robot sees and hears, decides where it looks, and tells the MovementManager."""

import math
import time
import logging
import threading
from typing import Any
from dataclasses import replace

import numpy as np

from reachy_mini import ReachyMini
from reachy_mini_conversation_app.streaming import audio_to_float32
from reachy_mini_conversation_app.attention.focus import Focus, Person
from reachy_mini_conversation_app.attention.settings import AttentionSettings
from reachy_mini_conversation_app.attention.perception import DetectionStream, sound_yaw


logger = logging.getLogger(__name__)

TICK_S = 0.05
# A loud sound counts while it is this recent.
_LOUD_FOR_S = 0.3
# Sounds right after the robot speaks are its own voice and its echo.
_SPEECH_TAIL_S = 0.6
# At most one turn toward the same sound this often.
_SOUND_REPEAT_S = 1.5


class AttentionController:
    """Turn toward sounds, follow people and pan when idle, as the current settings allow."""

    def __init__(self, robot: ReachyMini, movement_manager: Any, settings: AttentionSettings) -> None:
        """Drive ``movement_manager``'s gaze from ``robot``'s camera and mic array."""
        self._robot = robot
        self._movement_manager = movement_manager
        self._settings = settings
        self._lock = threading.Lock()
        self._people: list[Person] | None = None
        self._loud_at = -math.inf
        self._focus = Focus(settings, time.monotonic())
        self._detection = DetectionStream(robot, lambda: self._settings, self._receive_people)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._doa_available = True

    @property
    def settings(self) -> AttentionSettings:
        """The settings in use."""
        return self._settings

    def update_settings(self, settings: AttentionSettings) -> None:
        """Use ``settings`` from the next tick; reconnects the detect stream when it changed."""
        previous, self._settings = self._settings, settings
        self._focus.settings = settings
        detection_fields = ("tracking_enabled", "detect_url", "detect_model", "detect_fps", "min_confidence")
        if any(getattr(previous, name) != getattr(settings, name) for name in detection_fields):
            self._detection.restart()

    def set_tracking_enabled(self, enabled: bool) -> None:
        """Start or stop following people until the next restart, without changing the saved settings."""
        self.update_settings(replace(self._settings, tracking_enabled=enabled))

    def describe(self) -> dict[str, Any]:
        """Return the settings plus what attention is doing, for the dashboard."""
        return {
            **self._settings.to_dict(),
            "mode": self._focus.mode,
            "detector": self._detection.state,
            "sound_available": self._doa_available,
        }

    def hear(self, frame: Any) -> None:
        """Note the loudness of one microphone frame; called from the audio loop."""
        samples = audio_to_float32(frame)
        if samples.size == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(samples))))
        if rms > 0 and 20 * math.log10(rms) > self._settings.noise_threshold_dbfs:
            self._loud_at = time.monotonic()

    def start(self) -> None:
        """Start the detect stream and the decision loop."""
        self._stop.clear()
        self._detection.start()
        self._thread = threading.Thread(target=self._run, daemon=True, name="attention")
        self._thread.start()

    def stop(self) -> None:
        """Stop both threads and hand the gaze back to straight ahead."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._detection.stop()
        self._movement_manager.set_gaze(None)

    def _receive_people(self, people: list[Person]) -> None:
        with self._lock:
            self._people = people

    def _run(self) -> None:
        last_sound: tuple[float, float] | None = None  # (time, yaw)
        speaking_until = -math.inf
        while not self._stop.wait(TICK_S):
            now = time.monotonic()
            settings = self._settings
            with self._lock:
                people, self._people = self._people, None
            if not settings.tracking_enabled:
                people = None

            busy = self._movement_manager.is_speaking()
            if busy:
                speaking_until = now + _SPEECH_TAIL_S
            heard: float | None = None
            if settings.sound_turn_enabled and now > speaking_until:
                heard = self._sound(now)
                if heard is not None and last_sound is not None:
                    repeat_time, repeat_yaw = last_sound
                    if now - repeat_time < _SOUND_REPEAT_S and abs(heard - repeat_yaw) < math.radians(30.0):
                        heard = None
                if heard is not None:
                    last_sound = (now, heard)

            try:
                gaze = self._focus.update(now, people, heard, busy)
            except Exception:
                logger.exception("Attention update failed; looking straight ahead")
                gaze = None
            self._movement_manager.set_gaze(gaze)

    def _sound(self, now: float) -> float | None:
        """Return the world yaw of speech or a loud sound heard now, if the mic array places it."""
        try:
            reading = self._robot.media.get_DoA()
        except Exception as e:
            logger.debug("Mic array read failed: %s", e)
            reading = None
        self._doa_available = reading is not None
        if reading is None:
            return None
        angle, speech = reading
        if not speech and now - self._loud_at > _LOUD_FOR_S:
            return None
        return sound_yaw(angle, self._robot.get_current_head_pose())
