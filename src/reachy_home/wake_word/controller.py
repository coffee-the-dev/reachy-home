"""Runtime state machine for wake word standby, awake follow-up window, and pluggable detectors."""

import time
import logging
import threading
from typing import Any
from pathlib import Path
from collections import deque
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from reachy_home.activity_log import activity
from reachy_home.wake_word.detector import WakeDetection, WakeModelInfo, WakeWordDetector
from reachy_home.wake_word.settings import SUPPORTED_ENGINES, WakeWordSettings
from reachy_home.wake_word.openwakeword import (
    SAMPLE_RATE,
    OpenWakeWordDetector,
    save_custom_model,
    delete_custom_model,
    list_available_models,
    resolve_custom_models_dir,
)


logger = logging.getLogger(__name__)

# Audio kept while in standby so a wake utterance ("Hey Jarvis, what's the weather?") flows cleanly into the LLM.
PRE_ROLL_S = 1.2

DetectorFactory = Callable[[WakeWordSettings, Path], WakeWordDetector]


def _build_default_detector(settings: WakeWordSettings, custom_dir: Path) -> WakeWordDetector:
    if settings.engine == "openwakeword":
        return OpenWakeWordDetector(settings.model, threshold=settings.threshold, custom_dir=custom_dir)
    raise ValueError(f"Unsupported wake word engine: {settings.engine!r}")


class WakeWordController:
    """Gate microphone audio behind a configurable wake word and follow-up conversation window."""

    def __init__(
        self,
        settings: WakeWordSettings | None = None,
        *,
        instance_path: str | Path | None = None,
        detector_factory: DetectorFactory | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize wake word state; when enabled, start silently in standby."""
        self._lock = threading.Lock()
        self._custom_dir = resolve_custom_models_dir(instance_path)
        self._detector_factory = detector_factory or _build_default_detector
        self._clock = clock
        self._settings = settings or WakeWordSettings()
        self._detector: WakeWordDetector | None = None
        self._error: str | None = None
        self._state = "standby" if self._settings.enabled else "disabled"
        self._last_activity_at = self._clock()
        self._last_trigger_at = -float("inf")
        self._last_trigger_model: str | None = None
        self._last_trigger_score: float | None = None
        self._pre_roll: deque[NDArray[np.int16]] = deque()
        self._pre_roll_samples = 0
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

        if self._settings.enabled:
            try:
                self._detector = self._detector_factory(self._settings, self._custom_dir)
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                logger.warning("Wake word detector could not start (%s); staying in standby until fixed", self._error)

    @property
    def settings(self) -> WakeWordSettings:
        """Return the active wake word settings."""
        with self._lock:
            return self._settings

    @property
    def state(self) -> str:
        """Return ``'disabled'``, ``'standby'``, or ``'awake'``."""
        with self._lock:
            return self._state

    @property
    def in_standby(self) -> bool:
        """Whether wake word mode is enabled and waiting for a wake word."""
        with self._lock:
            return self._state == "standby"

    @property
    def custom_models_dir(self) -> Path:
        """Directory holding user-supplied openWakeWord ``.onnx`` models."""
        return self._custom_dir

    def listen(self, listener: Callable[[dict[str, Any]], None]) -> None:
        """Subscribe to state and configuration snapshots."""
        with self._lock:
            self._listeners.append(listener)

    def _notify(self) -> None:
        snapshot = self.describe()
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(snapshot)
            except Exception:
                logger.debug("wake word listener raised (ignored)", exc_info=True)

    def _clear_pre_roll_unlocked(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_samples = 0

    def _append_pre_roll_unlocked(self, rate: int, frame: NDArray[np.int16]) -> None:
        copy = np.asarray(frame, dtype=np.int16).reshape(-1).copy()
        self._pre_roll.append(copy)
        self._pre_roll_samples += copy.size
        max_samples = int(PRE_ROLL_S * rate)
        while self._pre_roll and self._pre_roll_samples - self._pre_roll[0].size >= max_samples:
            dropped = self._pre_roll.popleft()
            self._pre_roll_samples -= dropped.size

    def _take_pre_roll_unlocked(self) -> NDArray[np.int16]:
        if not self._pre_roll:
            return np.empty(0, dtype=np.int16)
        combined = np.concatenate(list(self._pre_roll))
        self._clear_pre_roll_unlocked()
        return combined

    def describe(self) -> dict[str, Any]:
        """Return settings, available models, and live standby/awake status for the UI and RPC."""
        with self._lock:
            settings = self._settings
            state = self._state
            remaining: float | None = None
            if state == "awake":
                elapsed = max(0.0, self._clock() - self._last_activity_at)
                remaining = round(max(0.0, settings.window_s - elapsed), 1)
            last_score = self._detector.last_score if self._detector is not None else 0.0
            payload: dict[str, Any] = {
                **settings.to_dict(),
                "state": state,
                "available_engines": list(SUPPORTED_ENGINES),
                "models": [model.to_dict() for model in list_available_models(self._custom_dir)],
                "window_remaining_s": remaining,
                "last_score": round(float(last_score), 3),
                "last_trigger_model": self._last_trigger_model,
                "last_trigger_score": (
                    round(float(self._last_trigger_score), 3) if self._last_trigger_score is not None else None
                ),
                "error": self._error,
            }
            return payload

    def update_settings(self, new_settings: WakeWordSettings) -> dict[str, Any]:
        """Apply new wake word settings live, loading or swapping the detector if needed."""
        with self._lock:
            current = self._settings
            need_reload = new_settings.enabled and (
                self._detector is None or new_settings.engine != current.engine or new_settings.model != current.model
            )

        loaded_detector: WakeWordDetector | None = None
        if need_reload:
            # Build outside the lock so model download/load never blocks microphone frames.
            loaded_detector = self._detector_factory(new_settings, self._custom_dir)

        note: str | None = None
        with self._lock:
            previous = self._settings
            self._settings = new_settings
            if not new_settings.enabled:
                self._detector = None
                self._error = None
                self._state = "disabled"
                self._clear_pre_roll_unlocked()
                if previous.enabled:
                    note = "wake word off (always listening)"
            else:
                if loaded_detector is not None:
                    self._detector = loaded_detector
                elif self._detector is not None:
                    self._detector.set_threshold(new_settings.threshold)
                self._error = None
                if not previous.enabled:
                    self._state = "standby"
                    self._clear_pre_roll_unlocked()
                    if self._detector is not None:
                        self._detector.reset()
                    note = f"wake word on ({new_settings.model})"
                elif new_settings.model != previous.model or new_settings.engine != previous.engine:
                    self._clear_pre_roll_unlocked()
                    if self._detector is not None:
                        self._detector.reset()
                    note = f"wake word set to {new_settings.model}"

        if note is not None:
            activity.note("wake", note)
        self._notify()
        return self.describe()

    def wake(self, by: str = "the page") -> dict[str, Any]:
        """Open the follow-up conversation window immediately when wake word mode is enabled."""
        changed = False
        with self._lock:
            if self._settings.enabled:
                now = self._clock()
                self._last_activity_at = now
                if self._state != "awake":
                    self._state = "awake"
                    self._clear_pre_roll_unlocked()
                    if self._detector is not None:
                        self._detector.reset()
                    changed = True
        if changed:
            activity.note("wake", f"awake ({by})")
            self._notify()
        return self.describe()

    def standby(self, by: str = "the page") -> dict[str, Any]:
        """Return to standby immediately when wake word mode is enabled."""
        changed = False
        with self._lock:
            if self._settings.enabled and self._state != "standby":
                self._state = "standby"
                self._clear_pre_roll_unlocked()
                if self._detector is not None:
                    self._detector.reset()
                changed = True
        if changed:
            activity.note("wake", f"standby ({by})")
            self._notify()
        return self.describe()

    def open_window(self, by: str = "greeting") -> None:
        """Open or refresh the awake window after the robot speaks proactively (e.g. a sight greeting)."""
        changed = False
        with self._lock:
            if not self._settings.enabled:
                return
            self._last_activity_at = self._clock()
            if self._state == "standby":
                self._state = "awake"
                self._clear_pre_roll_unlocked()
                if self._detector is not None:
                    self._detector.reset()
                changed = True
        if changed:
            activity.note("wake", f"awake ({by})")
            self._notify()

    def note_activity(self) -> None:
        """Reset the follow-up countdown while a conversation is awake."""
        with self._lock:
            if self._state == "awake":
                self._last_activity_at = self._clock()

    def tick(self, *, busy: bool) -> bool:
        """Advance the awake follow-up timer; return True when transitioning back to standby."""
        expired = False
        with self._lock:
            if self._state != "awake":
                return False
            now = self._clock()
            if busy:
                self._last_activity_at = now
                return False
            if now - self._last_activity_at >= self._settings.window_s:
                self._state = "standby"
                self._clear_pre_roll_unlocked()
                if self._detector is not None:
                    self._detector.reset()
                expired = True
        if expired:
            activity.note("wake", "returned to standby")
            self._notify()
        return expired

    def process_audio(
        self,
        rate: int,
        frame: NDArray[np.int16],
        *,
        speaking: bool,
    ) -> tuple[WakeDetection, NDArray[np.int16]] | None:
        """Feed one microphone frame while in standby; return ``(detection, pre_roll)`` when woken."""
        detection: WakeDetection | None = None
        pre_roll = np.empty(0, dtype=np.int16)
        with self._lock:
            if self._state != "standby":
                return None
            if speaking:
                self._clear_pre_roll_unlocked()
                return None
            detector = self._detector
            if detector is None:
                return None
            self._append_pre_roll_unlocked(rate, frame)
            if rate != SAMPLE_RATE:
                return None
            try:
                candidate = detector.process(frame, rate)
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                logger.warning("Wake word detector failed on audio frame: %s", exc)
                return None
            if candidate is None:
                return None
            now = self._clock()
            if now - self._last_trigger_at < self._settings.cooldown_s:
                return None
            self._last_trigger_at = now
            self._last_activity_at = now
            self._last_trigger_model = candidate.model
            self._last_trigger_score = candidate.score
            self._state = "awake"
            pre_roll = self._take_pre_roll_unlocked()
            detector.reset()
            detection = candidate

        activity.note("wake", f"woke on {detection.model} ({detection.score:.2f})")
        self._notify()
        return detection, pre_roll

    def upload_model(self, filename: str, payload: bytes) -> WakeModelInfo:
        """Validate and save a custom openWakeWord ``.onnx`` model, then notify listeners."""
        info = save_custom_model(self._custom_dir, filename, payload)
        self._notify()
        return info

    def delete_model(self, model_id: str) -> None:
        """Delete a custom model unless it is currently active while wake word mode is enabled."""
        with self._lock:
            if self._settings.enabled and self._settings.model == model_id:
                raise ValueError("Switch to another model or disable wake word before deleting this model")
        delete_custom_model(self._custom_dir, model_id)
        self._notify()
