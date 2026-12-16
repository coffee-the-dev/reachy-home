"""Pluggable wake word detector interface and model catalog types."""

from typing import Protocol
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class WakeDetection:
    """A single wake word trigger returned by a detector."""

    model: str
    score: float


@dataclass(frozen=True)
class WakeModelInfo:
    """Metadata describing an available wake word model."""

    id: str
    label: str
    source: str  # "builtin" or "custom"
    cached: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize for JSON-RPC responses."""
        return {
            "id": self.id,
            "label": self.label,
            "source": self.source,
            "cached": self.cached,
        }


class WakeWordDetector(Protocol):
    """Streaming detector interface implemented by each wake word engine."""

    last_score: float

    def process(self, audio: NDArray[np.int16], sample_rate: int) -> WakeDetection | None:
        """Consume mono 16-bit PCM audio and return a detection when triggered."""
        ...

    def set_threshold(self, threshold: float) -> None:
        """Update detection threshold without rebuilding the underlying model."""
        ...

    def reset(self) -> None:
        """Clear internal audio and feature state between standby windows."""
        ...
