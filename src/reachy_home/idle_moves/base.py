"""Base classes for reachy_alive's idle moves: SDK moves that also name the sounds they start.

A ``PhasedMove`` is written in code, one phase per sound, each phase as long as its sound. A ``LibraryMove``
plays a recorded move and its sound.
"""

import wave
import itertools
from abc import abstractmethod
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini.motion.move import Move
from reachy_mini.motion.recorded_move import RecordedMoves


NEUTRAL_ANTENNAS_RAD = (-0.1745, 0.1745)  # ~10° off vertical: straight up is where the antennas jitter
NEUTRAL_BODY_YAW_RAD = 0.0
# A recording's evaluate() raises at its last frame: read it just before, like the SDK's play_move.
RECORDING_END_MARGIN_S = 0.01
SOUNDS_DIR = Path(__file__).resolve().parent / "sounds"

Pose = tuple[NDArray[np.float64], NDArray[np.float64], float]


@dataclass(frozen=True)
class SoundCue:
    """A sound a move starts, ``at_s`` seconds after it starts."""

    at_s: float
    path: Path


def alternating_sign(elapsed_s: float, half_period_s: float) -> int:
    """Return +1 or -1, switching every ``half_period_s``; keep it at 0.02 s or more to reach the robot."""
    return 1 if int(elapsed_s / half_period_s) % 2 == 0 else -1


def interpolate(start: float, end: float, p: float) -> float:
    """Return the value ``p`` (0 to 1) of the way from ``start`` to ``end``."""
    return start + (end - start) * p


def mirrored_antennas(antenna: float) -> NDArray[np.float64]:
    """Return both antennas, in the SDK's (right, left) order, mirroring the right one."""
    return np.array([antenna, -antenna], dtype=np.float64)


class IdleMove(Move):  # type: ignore[misc]
    """An SDK move that also names the sounds it starts."""

    sound_cues: tuple[SoundCue, ...] = ()

    @property
    def name(self) -> str:
        """Lowercase name derived from the class name: ``DeepBreath`` becomes ``deep-breath``."""
        return "".join(f"-{char.lower()}" if char.isupper() else char for char in type(self).__name__).lstrip("-")

    def draw_variations(self) -> None:
        """Draw what varies between plays, once before each play."""


class PhasedMove(IdleMove):
    """A move built as a sequence of phases, each timed by its own sound."""

    # Ordered phases and the sound file (under SOUNDS_DIR/<name>) each one starts with, or None for a silent phase.
    PHASE_SOUNDS: dict[str, str | None] = {}
    SILENT_PHASE_DURATIONS_S: dict[str, float] = {}
    # Extra silence after a phase's sound, to tune the rhythm without editing the .wav files.
    PHASE_PADDING_S: dict[str, float] = {}

    def __init__(self) -> None:
        """Read each phase's duration from its sound file and cue its sound."""
        durations = [self._phase_duration(phase) for phase in self.PHASE_SOUNDS]
        self.phase_ends_s = dict(zip(self.PHASE_SOUNDS, itertools.accumulate(durations), strict=True))
        self._duration = sum(durations)
        phase_starts_s = [0.0, *list(self.phase_ends_s.values())[:-1]]
        self.sound_cues = tuple(
            SoundCue(at_s=start_s, path=self._sound_path(sound))
            for start_s, sound in zip(phase_starts_s, self.PHASE_SOUNDS.values(), strict=True)
            if sound is not None
        )

    @property
    def duration(self) -> float:
        """Total of the phase durations."""
        return self._duration

    def evaluate(self, t: float) -> Pose:
        """Return the pose of the phase running ``t`` seconds into the move."""
        phase_start = 0.0
        for phase, phase_end in self.phase_ends_s.items():
            if t < phase_end:
                return self._pose_at(phase, (t - phase_start) / (phase_end - phase_start), t)
            phase_start = phase_end
        # t can overshoot the last phase by a fraction of a tick.
        return self._pose_at(phase, 1.0, t)

    @abstractmethod
    def _pose_at(self, phase: str, p: float, elapsed_s: float) -> Pose:
        """Return the pose ``p`` (0 to 1) of the way through ``phase``, ``elapsed_s`` into the move."""

    def _sound_path(self, sound: str) -> Path:
        return SOUNDS_DIR / self.name / sound

    def _phase_duration(self, phase: str) -> float:
        """Return a phase's sound length, or its silent duration, plus its padding."""
        sound = self.PHASE_SOUNDS[phase]
        if sound is None:
            length = self.SILENT_PHASE_DURATIONS_S[phase]
        else:
            with wave.open(str(self._sound_path(sound))) as wav:
                length = wav.getnframes() / wav.getframerate()
        return length + self.PHASE_PADDING_S.get(phase, 0.0)


class LibraryMove(IdleMove):
    """A named move from a recorded-moves library, with its recorded sound cued at the start."""

    def __init__(self, move_name: str, library: RecordedMoves) -> None:
        """Load the recording."""
        self.move_name = move_name
        self._recording = library.get(move_name)
        sound = self._recording.sound_path
        if sound is not None:
            self.sound_cues = (SoundCue(at_s=0.0, path=sound),)

    @property
    def name(self) -> str:
        """The recording's name."""
        return self.move_name

    @property
    def duration(self) -> float:
        """The recording's duration."""
        return float(self._recording.duration)

    def evaluate(self, t: float) -> Pose:
        """Return the recorded pose ``t`` seconds in."""
        head, antennas, body_yaw = self._recording.evaluate(min(t, self.duration - RECORDING_END_MARGIN_S))
        return head, np.asarray(antennas, dtype=np.float64), body_yaw
