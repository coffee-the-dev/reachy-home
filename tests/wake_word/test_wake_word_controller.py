"""Wake word controller state machine: standby, detection pre-roll, follow-up window, and live reload."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from reachy_home.wake_word.detector import WakeDetection
from reachy_home.wake_word.settings import WakeWordSettings
from reachy_home.wake_word.controller import WakeWordController


class _FakeDetector:
    """Programmable wake word detector for deterministic controller tests."""

    def __init__(self, model_id: str, threshold: float) -> None:
        self.model_id = model_id
        self.threshold = threshold
        self.last_score = 0.0
        self.next_score = 0.0
        self.reset_count = 0

    def process(self, audio: NDArray[np.int16], sample_rate: int) -> WakeDetection | None:
        self.last_score = self.next_score
        if self.last_score >= self.threshold:
            return WakeDetection(model=self.model_id, score=self.last_score)
        return None

    def set_threshold(self, threshold: float) -> None:
        self.threshold = threshold

    def reset(self) -> None:
        self.reset_count += 1
        self.last_score = 0.0


def test_standby_detection_pre_roll_and_follow_up_window(tmp_path: Path) -> None:
    """Wake triggers move standby -> awake with pre-roll audio, stay open while busy, then return to standby."""
    now = [100.0]
    created: list[_FakeDetector] = []

    def factory(settings: WakeWordSettings, _custom_dir: Path) -> _FakeDetector:
        det = _FakeDetector(settings.model, settings.threshold)
        created.append(det)
        return det

    controller = WakeWordController(
        WakeWordSettings(enabled=True, model="hey_jarvis", threshold=0.5, window_s=10.0, cooldown_s=2.0),
        instance_path=tmp_path,
        detector_factory=factory,
        clock=lambda: now[0],
    )
    snapshots: list[str] = []
    controller.listen(lambda snap: snapshots.append(str(snap["state"])))

    assert controller.state == "standby"
    assert controller.in_standby

    frame_a = np.full(1600, 10, dtype=np.int16)
    frame_b = np.full(1600, 20, dtype=np.int16)

    # First frame stays in standby (score 0.0) and enters pre-roll.
    assert controller.process_audio(16000, frame_a, speaking=False) is None
    assert controller.in_standby

    # Speaking ignores audio and clears pre-roll so robot voice cannot trigger or leak.
    created[0].next_score = 0.9
    assert controller.process_audio(16000, frame_a, speaking=True) is None
    assert controller.in_standby

    # Now user speaks the wake word across frame_a then triggers on frame_b.
    created[0].next_score = 0.1
    assert controller.process_audio(16000, frame_a, speaking=False) is None
    created[0].next_score = 0.92
    triggered = controller.process_audio(16000, frame_b, speaking=False)
    assert triggered is not None
    detection, pre_roll = triggered
    assert detection == WakeDetection(model="hey_jarvis", score=0.92)
    np.testing.assert_array_equal(pre_roll, np.concatenate((frame_a, frame_b)))
    assert controller.state == "awake"
    assert not controller.in_standby

    # Busy speech keeps the follow-up window alive even past 10 s.
    now[0] = 115.0
    assert not controller.tick(busy=True)
    assert controller.state == "awake"

    # 9 s of quiet stays awake; 10 s returns to standby.
    now[0] = 124.0
    assert not controller.tick(busy=False)
    assert controller.state == "awake"
    now[0] = 125.0
    assert controller.tick(busy=False)
    assert controller.state == "standby"
    assert snapshots == ["awake", "standby"]


def test_cooldown_and_open_window_on_proactive_greeting(tmp_path: Path) -> None:
    """Cooldown suppresses rapid re-triggers; sight greetings open the follow-up window."""
    now = [10.0]
    detectors: list[_FakeDetector] = []

    def factory(settings: WakeWordSettings, _custom_dir: Path) -> _FakeDetector:
        det = _FakeDetector(settings.model, settings.threshold)
        det.next_score = 0.95
        detectors.append(det)
        return det

    controller = WakeWordController(
        WakeWordSettings(enabled=True, cooldown_s=3.0, window_s=5.0),
        instance_path=tmp_path,
        detector_factory=factory,
        clock=lambda: now[0],
    )
    frame = np.full(1600, 5, dtype=np.int16)

    assert controller.process_audio(16000, frame, speaking=False) is not None
    controller.standby("test")
    now[0] = 11.0  # within 3 s cooldown
    assert controller.process_audio(16000, frame, speaking=False) is None
    assert controller.in_standby

    # Proactive greeting opens the window so the user can reply without repeating the wake word.
    controller.open_window("response")
    assert controller.state == "awake"
    now[0] = 16.0
    assert controller.tick(busy=False)
    assert controller.state == "standby"


def test_live_settings_reload_and_graceful_startup_failure(tmp_path: Path) -> None:
    """Threshold updates in place, model swap reloads, and startup load errors do not crash."""
    created: list[str] = []

    def failing_factory(_settings: WakeWordSettings, _custom_dir: Path) -> _FakeDetector:
        raise OSError("network offline")

    broken = WakeWordController(
        WakeWordSettings(enabled=True, model="hey_jarvis"),
        instance_path=tmp_path,
        detector_factory=failing_factory,
    )
    assert broken.state == "standby"
    assert "network offline" in str(broken.describe()["error"])

    def factory(settings: WakeWordSettings, _custom_dir: Path) -> _FakeDetector:
        created.append(settings.model)
        return _FakeDetector(settings.model, settings.threshold)

    controller = WakeWordController(WakeWordSettings(enabled=False), instance_path=tmp_path, detector_factory=factory)
    assert controller.state == "disabled"
    assert created == []

    # Enabling loads the model and enters standby.
    controller.update_settings(WakeWordSettings(enabled=True, model="hey_jarvis", threshold=0.5))
    assert controller.state == "standby"
    assert created == ["hey_jarvis"]

    # Threshold tweak does not reload the model.
    controller.update_settings(WakeWordSettings(enabled=True, model="hey_jarvis", threshold=0.75))
    assert created == ["hey_jarvis"]

    # Switching models reloads.
    controller.update_settings(WakeWordSettings(enabled=True, model="alexa", threshold=0.75))
    assert created == ["hey_jarvis", "alexa"]

    # Active custom model cannot be deleted while enabled.
    with pytest.raises(ValueError, match="Switch to another model"):
        controller.delete_model("alexa")

    # Disabling leaves standby and returns to always-listening.
    controller.update_settings(WakeWordSettings(enabled=False, model="alexa"))
    assert controller.state == "disabled"
