"""Wake word settings validation, env loading, and settings.json persistence."""

from pathlib import Path

import pytest

from reachy_home.settings_store import AppSettings, read_settings, update_settings
from reachy_home.wake_word.settings import WakeWordSettings


def test_defaults_and_from_dict_round_trip() -> None:
    """Valid partial updates merge onto the base settings and serialize cleanly."""
    defaults = WakeWordSettings()
    assert not defaults.enabled
    assert defaults.engine == "openwakeword"
    assert defaults.model == "hey_jarvis"

    updated = WakeWordSettings.from_dict(
        {"enabled": True, "model": "hey_reachy", "threshold": 0.65, "window_s": 30, "cooldown_s": 2},
        base=defaults,
    )
    assert updated == WakeWordSettings(
        enabled=True,
        engine="openwakeword",
        model="hey_reachy",
        threshold=0.65,
        window_s=30.0,
        cooldown_s=2.0,
    )
    assert WakeWordSettings.from_dict(updated.to_dict()) == updated


@pytest.mark.parametrize(
    "patch",
    [
        {"unknown_key": 1},
        {"enabled": "yes"},
        {"engine": "whisper"},
        {"model": "   "},
        {"threshold": True},
        {"threshold": 0.01},
        {"threshold": 1.0},
        {"window_s": -1.0},
        {"window_s": 999.0},
        {"cooldown_s": -0.5},
        {"cooldown_s": float("nan")},
    ],
)
def test_invalid_wake_word_settings_raise(patch: dict[str, object]) -> None:
    """Out-of-range, mistyped, and unknown settings are rejected."""
    with pytest.raises(ValueError):
        WakeWordSettings.from_dict(patch)


def test_from_env_and_stored_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Env vars form the starting defaults; corrupt stored dicts fall back to them."""
    monkeypatch.setenv("WAKE_WORD_ENABLED", "true")
    monkeypatch.setenv("WAKE_WORD_MODEL", "alexa")
    monkeypatch.setenv("WAKE_WORD_THRESHOLD", "0.7")
    monkeypatch.setenv("WAKE_WORD_WINDOW_S", "45")
    monkeypatch.setenv("WAKE_WORD_COOLDOWN_S", "2.5")

    env_settings = WakeWordSettings.from_env()
    assert env_settings == WakeWordSettings(
        enabled=True,
        engine="openwakeword",
        model="alexa",
        threshold=0.7,
        window_s=45.0,
        cooldown_s=2.5,
    )
    assert WakeWordSettings.from_stored({"threshold": "bad"}, defaults=env_settings) == env_settings
    assert WakeWordSettings.from_stored({"model": "hey_mycroft"}, defaults=env_settings).model == "hey_mycroft"


def test_settings_store_persists_wake_word(tmp_path: Path) -> None:
    """Wake word settings round-trip through settings.json."""
    payload = WakeWordSettings(enabled=True, model="alexa", threshold=0.6, window_s=15.0).to_dict()
    update_settings(tmp_path, AppSettings(wake_word=payload))
    loaded = read_settings(tmp_path)
    assert loaded.wake_word == payload
