"""Cut the microphone stream into utterances for voice identification, and encode audio as WAV."""

import io
import wave
from collections import deque
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


# Audio kept from before the detector fired: it only calls speech once it is sure, a little late.
PRE_ROLL_S = 0.3
# The speaker-id service wants at least a second of speech.
MIN_SPEECH_S = 1.0
# A longer clip identifies no better and costs upload.
MAX_UTTERANCE_S = 10.0


def encode_wav(rate: int, samples: NDArray[np.int16]) -> bytes:
    """Return mono 16-bit ``samples`` as a WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


class UtteranceRecorder:
    """Collect each stretch of speech, with a short pre-roll, and hand it to ``on_utterance`` when it ends.

    ``listening`` is the conversation's own speech detection (local VAD or server VAD). An utterance is dropped when
    it is shorter than a second of speech or the robot was speaking during it: that is its own voice.
    """

    def __init__(self, on_utterance: Callable[[int, NDArray[np.int16]], None]) -> None:
        """Call ``on_utterance(rate, samples)`` for every utterance worth identifying."""
        self._on_utterance = on_utterance
        self._pre_roll: deque[NDArray[np.int16]] = deque()
        self._clip: list[NDArray[np.int16]] | None = None
        self._clip_samples = 0
        self._speech_samples = 0
        self._robot_spoke = False

    def feed(self, rate: int, frame: NDArray[np.int16], listening: bool, speaking: bool) -> None:
        """Take one mono microphone frame; ``speaking`` is whether the robot is speaking now."""
        if not listening:
            if self._clip is not None:
                self._finish(rate)
            self._pre_roll.append(frame)
            while sum(map(len, self._pre_roll)) - len(self._pre_roll[0]) >= PRE_ROLL_S * rate:
                self._pre_roll.popleft()
            return
        if self._clip is None:
            self._clip, self._clip_samples = list(self._pre_roll), sum(map(len, self._pre_roll))
            self._pre_roll.clear()
            self._speech_samples, self._robot_spoke = 0, False
        self._robot_spoke |= speaking
        self._speech_samples += len(frame)
        if self._clip_samples < MAX_UTTERANCE_S * rate:
            self._clip.append(frame)
            self._clip_samples += len(frame)

    def _finish(self, rate: int) -> None:
        clip, self._clip = self._clip, None
        if clip is not None and not self._robot_spoke and self._speech_samples >= MIN_SPEECH_S * rate:
            self._on_utterance(rate, np.concatenate(clip))
