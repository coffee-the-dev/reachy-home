"""What the attention features do and how, as edited in Settings → Attention and stored in settings.json."""

import math
import logging
from typing import Any
from dataclasses import asdict, fields, replace, dataclass
from collections.abc import Mapping


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttentionSettings:
    """Switches and tuning for turning toward sounds, following people and the idle scan."""

    sound_turn_enabled: bool = True
    # A sound louder than this turns the head even when the mic array does not call it speech.
    noise_threshold_dbfs: float = -30.0
    tracking_enabled: bool = True
    detect_url: str = ""  # empty: no camera frames are sent
    detect_model: str = "yolo26s-pose"
    detect_fps: float = 8.0
    min_confidence: float = 0.5
    # How long to keep turning toward where someone left the frame before giving up.
    search_s: float = 4.0
    idle_scan_enabled: bool = True
    idle_scan_after_s: float = 60.0
    idle_scan_range_deg: float = 170.0
    idle_scan_speed_deg_s: float = 20.0

    def to_dict(self) -> dict[str, Any]:
        """Return every field, for settings.json and the dashboard."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any], base: "AttentionSettings | None" = None) -> "AttentionSettings":
        """Return ``base`` (or the defaults) with ``values`` applied; raises ValueError on the first invalid one."""
        known = {field.name: field for field in fields(cls)}
        changes: dict[str, Any] = {}
        for name, value in values.items():
            if name not in known:
                raise ValueError(f"unknown attention setting {name!r}")
            changes[name] = _validated(name, value, type(getattr(cls(), name)))
        return replace(base or cls(), **changes)

    @classmethod
    def from_stored(cls, values: Mapping[str, Any] | None) -> "AttentionSettings":
        """Read settings.json's copy, keeping the defaults (and logging why) when it is unusable."""
        try:
            return cls.from_dict(values or {})
        except ValueError as e:
            logger.warning("Ignoring stored attention settings: %s", e)
            return cls()


# Inclusive bounds for the numeric settings; the body turns at most 160° each way.
_BOUNDS: dict[str, tuple[float, float]] = {
    "noise_threshold_dbfs": (-90.0, 0.0),
    "detect_fps": (1.0, 30.0),
    "min_confidence": (0.05, 0.95),
    "search_s": (0.0, 30.0),
    "idle_scan_after_s": (5.0, 3600.0),
    "idle_scan_range_deg": (10.0, 170.0),
    "idle_scan_speed_deg_s": (2.0, 90.0),
}


def _validated(name: str, value: Any, kind: type) -> Any:
    if kind is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true or false")
        return value
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a number")
        low, high = _BOUNDS[name]
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low:g} and {high:g}")
        return float(value)
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    value = value.strip()
    if name == "detect_url":
        if value and not value.startswith(("ws://", "wss://")):
            raise ValueError("detect_url must start with ws:// or wss://")
    elif not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value
