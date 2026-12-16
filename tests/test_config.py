"""Tests for configuration helpers."""

import sys
import subprocess

import httpx
import pytest

from reachy_home import config


@pytest.mark.parametrize(
    "raw_value, expected",
    [
        ("45", 45.0),
        ("", config.DEFAULT_APP_TIMEOUT_MINUTES),  # unset/blank falls back to the default
        ("soon", config.DEFAULT_APP_TIMEOUT_MINUTES),  # unparseable falls back to the default
        ("0", None),  # non-positive disables the watchdog
        ("-1", None),
    ],
)
def test_resolve_app_timeout_minutes(monkeypatch, raw_value, expected) -> None:
    """The env timeout parses to minutes, falls back to the default, or disables on non-positive."""
    monkeypatch.setenv(config.APP_TIMEOUT_MINUTES_ENV, raw_value)

    assert config.resolve_app_timeout_minutes() == expected


@pytest.mark.parametrize(
    "raw_language, expected_language",
    [(None, "auto"), ("", "auto"), (" \t ", "auto"), ("auto", "auto"), ("en", "en"), (" zh ", "zh")],
)
def test_transcription_language_at_startup_and_reload(
    monkeypatch: pytest.MonkeyPatch, raw_language: str | None, expected_language: str
) -> None:
    """Startup and environment reloads default to auto while preserving explicit languages."""
    if raw_language is None:
        monkeypatch.delenv(config.REALTIME_TRANSCRIPTION_LANGUAGE_ENV, raising=False)
    else:
        monkeypatch.setenv(config.REALTIME_TRANSCRIPTION_LANGUAGE_ENV, raw_language)
    monkeypatch.setenv("PYTHONPATH", str(config.PROJECT_ROOT / "src"))

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from reachy_home.config import config; "
            f"assert config.REALTIME_TRANSCRIPTION_LANGUAGE == {expected_language!r}",
        ],
        check=True,
    )

    monkeypatch.setattr(config.config, "REALTIME_TRANSCRIPTION_LANGUAGE", "stale")
    config.refresh_runtime_config_from_env()

    assert config.config.REALTIME_TRANSCRIPTION_LANGUAGE == expected_language


@pytest.mark.parametrize("name", ["LOCAL_VAD_ENABLED", "LOCAL_BARGE_IN_ENABLED", "GESTURES_ENABLED"])
@pytest.mark.parametrize("raw_value, expected", [(None, True), ("true", True), ("false", False)])
def test_speech_and_gesture_flags_default_on_and_follow_environment(
    monkeypatch: pytest.MonkeyPatch, name: str, raw_value: str | None, expected: bool
) -> None:
    """Local detection, barge-in and gestures are on by default and follow an explicit environment value."""
    if raw_value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw_value)
    monkeypatch.setattr(config.config, name, not expected)
    config.refresh_runtime_config_from_env()
    assert getattr(config.config, name) is expected


@pytest.mark.parametrize(
    "raw_value, expected",
    [
        (None, "when_sure"),
        ("every_sentence", "every_sentence"),
        (" When-Unsure ", "when_unsure"),
        ("lots", "when_sure"),
    ],
)
def test_gestures_level_follows_environment(
    monkeypatch: pytest.MonkeyPatch, raw_value: str | None, expected: str
) -> None:
    """GESTURES_LEVEL defaults to the shipped level, is forgiving about spelling and ignores unknown values."""
    if raw_value is None:
        monkeypatch.delenv("GESTURES_LEVEL", raising=False)
    else:
        monkeypatch.setenv("GESTURES_LEVEL", raw_value)
    monkeypatch.setattr(config.config, "GESTURES_LEVEL", "unset")
    config.refresh_runtime_config_from_env()
    assert config.config.GESTURES_LEVEL == expected


def test_voices_are_listed_beside_the_direct_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """The local backend's voices replace the built-in list; a failed read keeps the last one; the hosted one is not asked."""
    requested: list[str] = []
    answers: list[httpx.Response] = [
        httpx.Response(200, json={"voices": ["brian", "default", "pip", "zoe"]}),
        httpx.Response(503),
        httpx.Response(
            200,
            json={
                "object": "list",
                "voices": [
                    {"name": "ada", "text": "hi", "frames": 10, "sample_rate": 44100},
                    {"name": "default"},
                    {"text": "nameless"},
                    "brian",
                ],
            },
        ),
    ]

    def get(url: str, **kwargs: object) -> httpx.Response:
        assert kwargs["headers"] == ({"Authorization": "Bearer local-key"} if len(requested) == 2 else {})
        requested.append(url)
        response = answers.pop(0)
        response.request = httpx.Request("GET", url)
        return response

    monkeypatch.setattr(config.httpx, "get", get)
    monkeypatch.setattr(config, "_live_voices", [])
    monkeypatch.setattr(config.config, "HF_TOKEN", "local-key")
    monkeypatch.setattr(config.config, "HF_REALTIME_CONNECTION_MODE", "local")
    monkeypatch.setattr(config.config, "HF_REALTIME_WS_URL", "ws://backend.lan:80/v1/realtime")

    assert config.refresh_available_voices() == ["brian", "pip", "zoe"]
    assert config.refresh_available_voices() == ["brian", "pip", "zoe"]
    assert requested == ["http://backend.lan:80/v1/audio/voices"] * 2

    monkeypatch.setattr(
        config.config, "HF_REALTIME_WS_URL", "wss://edge.example/tessera/v1/realtime?intent=conversation"
    )
    assert config.refresh_available_voices() == ["ada", "brian"]
    assert requested[-1] == "https://edge.example/tessera/v1/audio/voices"

    monkeypatch.setattr(config.config, "HF_REALTIME_CONNECTION_MODE", "deployed")
    config.refresh_available_voices()
    assert len(requested) == 3
