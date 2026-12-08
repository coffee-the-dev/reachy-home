"""Runs attention: gathers what the robot sees and hears, decides where it looks, and tells the MovementManager."""

import math
import time
import logging
import threading
from typing import Any
from dataclasses import replace
from collections.abc import Callable

import numpy as np

from reachy_mini import ReachyMini
from reachy_home.streaming import audio_to_float32
from reachy_home.activity_log import activity
from reachy_home.attention.gaze import (
    THRASH_WINDOW_S,
    BODY_SPEED_DEG_S,
    BODY_ACCEL_DEG_S2,
    THRASH_TRAVEL_DEG,
    Gaze,
    ThrashGuard,
)
from reachy_home.attention.focus import Focus, Person
from reachy_home.attention.settings import AttentionSettings
from reachy_home.attention.perception import Sighting, DetectionView, DetectionStream, sound_yaw


logger = logging.getLogger(__name__)

TICK_S = 0.05
# A loud sound counts while it is this recent.
_LOUD_FOR_S = 0.3
# Sounds while the robot speaks or moves, and this long after, are its own voice, motors and echo: turning toward
# them makes more noise to turn toward, and the robot spins.
_OWN_NOISE_TAIL_S = 0.6
_MOVING_RAD_S = math.radians(8.0)
# At most one turn toward a sound this often, wherever it comes from.
_SOUND_MIN_INTERVAL_S = 3.0
# After the thrash guard trips, the gaze is held still this long.
_THRASH_HOLD_S = 5.0
# On stop, wait this long at most for the gaze to come home (150° at the body's speed limit, braking included).
_HOME_TIMEOUT_S = 5.0
_HOME_RAD = math.radians(2.0)
# The camera hands each frame to one reader only: while the detect stream reads it, other readers take the frame it
# last sent, if this fresh, instead of racing it for the next one and getting nothing about half the time.
_FRAME_FRESH_S = 1.0


class AttentionController:
    """Turn toward sounds, follow people and pan when idle, as the current settings allow."""

    # Called with the name of the person followed, every tick that they are recognised; from the attention thread.
    on_face: Callable[[str], None] | None = None

    def __init__(self, robot: ReachyMini, movement_manager: Any, settings: AttentionSettings) -> None:
        """Drive ``movement_manager``'s gaze from ``robot``'s camera and mic array."""
        self._robot = robot
        self._movement_manager = movement_manager
        self._settings = settings
        self._lock = threading.Lock()
        self._people: list[Person] | None = None
        self._look: tuple[Gaze, float] | None = None
        self._holding_because = ""
        self._focus = Focus(settings, time.monotonic())
        self._detection = DetectionStream(robot, lambda: self._settings, self._receive_people)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # What the diagnostics page shows; written by the attention thread and the audio loop.
        self._loud_at = -math.inf
        self._level_dbfs: float | None = None
        self._doa: tuple[float, bool, float, float] | None = None  # angle, speech, world yaw, monotonic time
        self._last_sound: tuple[float, float, str] | None = None  # monotonic time, world yaw, trigger
        self._sound_status = "not listening yet"
        self._mode_since = time.monotonic()
        self._guard = ThrashGuard()
        self._moving = False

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

    def look(self, yaw: float, pitch: float, seconds: float) -> None:
        """Look toward world ``yaw``/``pitch`` (rad) for ``seconds``, ignoring people and sounds; any thread."""
        with self._lock:
            self._look = (Gaze(yaw, pitch), seconds)

    def describe(self) -> dict[str, Any]:
        """Return the settings plus what attention is doing, for the dashboard."""
        return {
            **self._settings.to_dict(),
            "mode": self._focus.mode,
            "detector": self._detection.state,
            "sound_available": self._doa is not None,
        }

    def last_view(self) -> DetectionView | None:
        """Return the last frame sent to the detect service and what it found."""
        return self._detection.view

    def latest_frame(self) -> bytes | None:
        """Return the camera's latest JPEG: the frame last sent for detection while fresh, else a new capture."""
        view = self._detection.view
        if view is not None and time.monotonic() - view.at < _FRAME_FRESH_S:
            return view.jpeg
        frame: bytes | None = self._robot.media.get_frame_jpeg()
        return frame

    def debug(self) -> dict[str, Any]:
        """Return everything attention knows right now, for the diagnostics page; angles in degrees."""
        now = time.monotonic()
        settings = self._settings
        detection = self._detection
        view = detection.view
        yaw, pitch, body = self._movement_manager.gaze_state()
        return {
            "settings": settings.to_dict(),
            "mode": self._focus.mode,
            "mode_for_s": now - self._mode_since,
            "focus": self._focus.snapshot(now),
            "gaze": {"yaw_deg": math.degrees(yaw), "pitch_deg": math.degrees(pitch), "body_deg": math.degrees(body)},
            "robot_speaking": self._movement_manager.is_speaking(),
            "robot_moving": self._moving,
            "guard": {
                "travel_deg": self._guard.travel_deg,
                "limit_deg": THRASH_TRAVEL_DEG,
                "window_s": THRASH_WINDOW_S,
                "body_speed_deg_s": BODY_SPEED_DEG_S,
                "body_accel_deg_s2": BODY_ACCEL_DEG_S2,
            },
            "detector": {
                "state": detection.state,
                "last_error": detection.last_error,
                "frames": detection.frames,
                "fps": detection.fps,
                "round_trip_ms": detection.round_trip_ms,
                "server_ms": detection.server_ms,
                "answer_age_s": None if view is None else now - view.at,
                "image": None if view is None else {"width": view.width, "height": view.height},
                "people": [] if view is None else [_describe_sighting(sight, settings) for sight in view.sightings],
            },
            "sound": self._describe_sound(now),
        }

    def hear(self, frame: Any) -> None:
        """Note the loudness of one microphone frame; called from the audio loop."""
        samples = audio_to_float32(frame)
        if samples.size == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(samples))))
        self._level_dbfs = 20 * math.log10(rms) if rms > 0 else -120.0
        if self._level_dbfs > self._settings.noise_threshold_dbfs:
            self._loud_at = time.monotonic()

    def start(self) -> None:
        """Start the detect stream and the decision loop."""
        self._stop.clear()
        self._detection.start()
        self._thread = threading.Thread(target=self._run, daemon=True, name="attention")
        self._thread.start()

    def stop(self) -> None:
        """Stop both threads and bring the gaze back to straight ahead, at its own speed."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._detection.stop()
        self._movement_manager.set_gaze(None)
        # Arrive before the movement loop stops: the daemon then returns the robot to zero in one second, which from
        # far round swings the body at twice its speed limit.
        deadline = time.monotonic() + _HOME_TIMEOUT_S
        while time.monotonic() < deadline and max(map(abs, self._movement_manager.gaze_state())) > _HOME_RAD:
            time.sleep(TICK_S)

    def _receive_people(self, people: list[Person]) -> None:
        with self._lock:
            self._people = people

    def _log(self, kind: str, text: str) -> None:
        activity.note(kind, text)

    def _run(self) -> None:
        deaf_until, deaf_because = -math.inf, ""
        last_at, (last_yaw, _, last_body) = time.monotonic(), self._movement_manager.gaze_state()
        # A sound can hand the gaze from one person to another within a tick: log who is followed, not just the mode.
        focus_on: tuple[str, object] = (self._focus.mode, None)
        while not self._stop.wait(TICK_S):
            now = time.monotonic()
            settings = self._settings
            with self._lock:
                people, self._people = self._people, None
                look, self._look = self._look, None
            if not settings.tracking_enabled:
                people = None

            yaw, pitch, body = self._movement_manager.gaze_state()
            elapsed = max(now - last_at, 1e-3)
            turning = max(abs(yaw - last_yaw), abs(body - last_body)) / elapsed > _MOVING_RAD_S
            last_at, last_yaw, last_body = now, yaw, body
            playing = self._movement_manager.is_playing_move()
            self._moving = turning or playing
            busy = self._movement_manager.is_speaking()
            if busy or self._moving:
                deaf_until = now + _OWN_NOISE_TAIL_S
                deaf_because = "the robot's own voice" if busy else "the robot's own motion"
            if self._guard.check(now, body):
                travel = self._guard.travel_deg
                logger.warning("Thrash guard: body turned %.0f° in %.0f s; holding still", travel, THRASH_WINDOW_S)
                self._log("guard", f"body turned {travel:.0f}° in {THRASH_WINDOW_S:.0f} s; holding still")
                self._focus.hold(now, _THRASH_HOLD_S, Gaze(yaw, pitch))
                self._holding_because = "after thrashing"
                self._guard.reset()
            elif look is not None:
                self._focus.hold(now, look[1], look[0])
                self._holding_because = "where asked to look"
            ignore = deaf_because if now <= deaf_until else None
            if self._focus.mode == "holding":
                ignore, people = f"the robot is holding still {self._holding_because}", None
            heard = self._listen(now, settings, ignore)

            try:
                gaze = self._focus.update(now, people, heard, busy, move_playing=playing)
            except Exception:
                logger.exception("Attention update failed; looking straight ahead")
                gaze = None
            self._movement_manager.set_gaze(gaze)
            followed = self._focus.following
            if followed is not None and followed.name is not None and self.on_face is not None:
                self.on_face(followed.name)

            now_on = (self._focus.mode, self._focus.snapshot(now)["track_id"])
            if now_on != focus_on:
                if now_on[0] != focus_on[0]:
                    self._mode_since = now
                focus_on = now_on
                self._log("mode", self._describe_mode())

    def _listen(self, now: float, settings: AttentionSettings, ignore_because: str | None) -> float | None:
        """Read the mic array; return the world yaw of a sound to turn toward, noting why when there is none."""
        try:
            reading = self._robot.media.get_DoA()
        except Exception as e:
            logger.debug("Mic array read failed: %s", e)
            reading = None
        if reading is None:
            self._doa, self._sound_status = None, "no reading from the mic array"
            return None
        angle, speech = reading
        yaw = sound_yaw(angle, self._robot.get_current_head_pose())
        self._doa = (angle, speech, yaw, now)

        loud = now - self._loud_at <= _LOUD_FOR_S
        # The array flags its own fan and motor noise as speech, from a direction fixed to the head: following that
        # spins the robot. It only places speech the conversation's voice detector also hears.
        voiced = speech and self._movement_manager.is_listening()
        if not (voiced or loud):
            self._sound_status = (
                "quiet; the mic array flags speech the voice detector does not hear" if speech else "quiet"
            )
            return None
        trigger = "speech" if voiced else "noise"
        if not settings.sound_turn_enabled:
            self._sound_status = f"heard {trigger}; turning toward sounds is off"
            return None
        if ignore_because is not None:
            self._sound_status = f"heard {trigger}; ignored as {ignore_because}"
            return None
        last = self._last_sound
        if last is not None and now - last[0] < _SOUND_MIN_INTERVAL_S:
            self._sound_status = f"heard {trigger}; last turn was only {now - last[0]:.1f} s ago"
            return None
        self._last_sound = (now, yaw, trigger)
        self._sound_status = f"turned toward {trigger}"
        self._log("sound", f"{trigger} at {math.degrees(yaw):+.0f}°")
        return yaw

    def _describe_sound(self, now: float) -> dict[str, Any]:
        doa = self._doa
        last = self._last_sound
        return {
            "doa": None
            if doa is None
            else {
                "angle_deg": math.degrees(doa[0]),
                "speech": doa[1],
                "yaw_deg": math.degrees(doa[2]),
                "age_s": now - doa[3],
            },
            "level_dbfs": self._level_dbfs,
            "threshold_dbfs": self._settings.noise_threshold_dbfs,
            "loud": now - self._loud_at <= _LOUD_FOR_S,
            "status": self._sound_status,
            "last": None
            if last is None
            else {"yaw_deg": math.degrees(last[1]), "trigger": last[2], "age_s": now - last[0]},
        }

    def _describe_mode(self) -> str:
        focus = self._focus.snapshot(time.monotonic())
        target = f"{focus['target_yaw_deg']:+.0f}°"
        descriptions = {
            "tracking": f"following person #{focus['track_id']} at {target}",
            "searching": f"searching toward {target}",
            "sound": f"turning to a sound at {target}",
            "scanning": f"scanning ±{self._settings.idle_scan_range_deg:.0f}°",
            "rest": f"resting at {target}",
            "holding": f"holding still at {target} {self._holding_because}",
        }
        return descriptions.get(self._focus.mode, self._focus.mode)


def _describe_sighting(sight: Sighting, settings: AttentionSettings) -> dict[str, Any]:
    return {
        "track_id": sight.person.track_id,
        "confidence": sight.confidence,
        "used": sight.confidence >= settings.min_confidence,
        "box": sight.box,
        "aim": sight.aim,
        "from_face": sight.from_face,
        "name": sight.person.name,
        "name_score": sight.person.name_score,
        "yaw_deg": math.degrees(sight.person.yaw),
        "pitch_deg": math.degrees(sight.person.pitch),
    }
