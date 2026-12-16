"""Wake word settings edited in Settings → Wake word and persisted in settings.json."""

import os
import math
import logging
from typing import Any
from dataclasses import asdict, fields, replace, dataclass
from collections.abc import Mapping


logger = logging.getLogger(__name__)

SUPPORTED_ENGINES: tuple[str, ...] = ("openwakeword",)
DEFAULT_ENGINE = "openwakeword"
DEFAULT_MODEL = "hey_jarvis"

_BOUNDS: dict[str, tuple[float, float]] = {
    "threshold": (0.05, 0.99),
    "window_s": (0.0, 600.0),
    "cooldown_s": (0.0, 10.0),
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    logger.warning("Ignoring invalid %s=%r; using default=%s", name, raw, default)
    return default


def _env_float(name: str, field_name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using default=%s", name, raw, default)
        return default
    low, high = _BOUNDS[field_name]
    if not math.isfinite(parsed) or not low <= parsed <= high:
        logger.warning("Ignoring out-of-range %s=%r; using default=%s", name, raw, default)
        return default
    return parsed


@dataclass(frozen=True)
class WakeWordSettings:
    """Configuration for wake word gating and detector sensitivity."""

    enabled: bool = False
    engine: str = DEFAULT_ENGINE
    model: str = DEFAULT_MODEL
    # Classifier score threshold in [0.05, 0.99] required to trigger a wake.
    threshold: float = 0.5
    # Seconds of quiet after speech/playback before returning from awake to standby.
    window_s: float = 20.0
    # Minimum seconds between consecutive wake triggers.
    cooldown_s: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        """Return every field, for settings.json and the settings API."""
        return asdict(self)

    @classmethod
    def from_env(cls) -> "WakeWordSettings":
        """Build default settings from environment variables."""
        raw_engine = (os.getenv("WAKE_WORD_ENGINE") or "").strip().lower()
        engine = raw_engine if raw_engine in SUPPORTED_ENGINES else DEFAULT_ENGINE
        if raw_engine and raw_engine not in SUPPORTED_ENGINES:
            logger.warning("Ignoring unknown WAKE_WORD_ENGINE=%r; using %s", raw_engine, DEFAULT_ENGINE)
        model = (os.getenv("WAKE_WORD_MODEL") or "").strip() or DEFAULT_MODEL
        return cls(
            enabled=_env_bool("WAKE_WORD_ENABLED", False),
            engine=engine,
            model=model,
            threshold=_env_float("WAKE_WORD_THRESHOLD", "threshold", cls.threshold),
            window_s=_env_float("WAKE_WORD_WINDOW_S", "window_s", cls.window_s),
            cooldown_s=_env_float("WAKE_WORD_COOLDOWN_S", "cooldown_s", cls.cooldown_s),
        )

    @classmethod
    def from_dict(
        cls,
        values: Mapping[str, Any],
        base: "WakeWordSettings | None" = None,
    ) -> "WakeWordSettings":
        """Return ``base`` (or the defaults) with ``values`` applied; raises ValueError on invalid entries."""
        known = {field.name: field for field in fields(cls)}
        changes: dict[str, Any] = {}
        for name, value in values.items():
            if name not in known:
                raise ValueError(f"unknown wake word setting {name!r}")
            changes[name] = _validated(name, value, type(getattr(cls(), name)))
        return replace(base or cls(), **changes)

    @classmethod
    def from_stored(
        cls,
        values: Mapping[str, Any] | None,
        *,
        defaults: "WakeWordSettings | None" = None,
    ) -> "WakeWordSettings":
        """Read settings.json's copy over ``defaults``, falling back with a warning when unusable."""
        base = defaults or cls.from_env()
        try:
            return cls.from_dict(values or {}, base=base)
        except ValueError as exc:
            logger.warning("Ignoring stored wake word settings: %s", exc)
            return base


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
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    cleaned = value.strip()
    if name == "engine":
        lowered = cleaned.lower()
        if lowered not in SUPPORTED_ENGINES:
            raise ValueError(f"unsupported wake word engine {cleaned!r}")
        return lowered
    return cleaned
