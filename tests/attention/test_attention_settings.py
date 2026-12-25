from unittest.mock import MagicMock

import pytest

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_home.attention_routes import register_attention_methods
from reachy_home.attention.settings import AttentionSettings


@pytest.mark.parametrize(
    "values",
    [
        {"idle_scan_range_deg": 210},
        {"detect_fps": "fast"},
        {"tracking_enabled": 1},
        {"detect_url": "https://gateway.example.com/v1/detect/stream"},
        {"unknown": True},
    ],
)
def test_invalid_values_are_refused(values: dict) -> None:
    """Out-of-range numbers, wrong types, non-WebSocket URLs and unknown names are rejected with a reason."""
    with pytest.raises(ValueError):
        AttentionSettings.from_dict(values)


def test_the_detect_service_can_be_cleared() -> None:
    """An empty URL turns the camera stream off; it is also the default, so the settings form can save it."""
    configured = AttentionSettings(detect_url="wss://gateway.example.com/v1/detect/stream")

    assert AttentionSettings.from_dict({"detect_url": " "}, configured) == AttentionSettings()


def test_unusable_stored_settings_fall_back_to_the_defaults() -> None:
    """A hand-broken settings.json cannot stop the app."""
    assert AttentionSettings.from_stored({"idle_scan_range_deg": "wide"}) == AttentionSettings()
    stored = AttentionSettings(idle_scan_enabled=False, search_s=2.5).to_dict()
    assert AttentionSettings.from_stored(stored) == AttentionSettings(idle_scan_enabled=False, search_s=2.5)


def _methods(attention: MagicMock, persist: MagicMock) -> dict:
    rpc = MagicMock()
    register_attention_methods(rpc, attention, persist)
    return {call.args[0]: call.args[1] for call in rpc.register.call_args_list}


def test_set_applies_and_saves_a_partial_change() -> None:
    """attention.set changes only the fields sent, applies them at once and saves them all."""
    attention = MagicMock(settings=AttentionSettings())
    persist = MagicMock()

    _methods(attention, persist)["attention.set"]({"idle_scan_range_deg": 90})

    applied = attention.update_settings.call_args.args[0]
    assert applied == AttentionSettings(idle_scan_range_deg=90.0)
    persist.assert_called_once_with(applied.to_dict())


def test_set_refuses_invalid_values_without_applying_or_saving() -> None:
    """An invalid value is an invalid-params error, and nothing changes."""
    attention = MagicMock(settings=AttentionSettings())
    persist = MagicMock()

    with pytest.raises(JsonRpcError):
        _methods(attention, persist)["attention.set"]({"detect_fps": 0})

    attention.update_settings.assert_not_called()
    persist.assert_not_called()
