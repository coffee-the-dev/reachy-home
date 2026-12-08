"""Quiet mode: the robot hears nothing and says nothing until someone says "Reachy, disable quiet mode".

While quiet, the conversation gets silence instead of the microphone, so nothing said reaches the model or the
transcript. To still hear the wake phrase, each utterance is transcribed here and thrown away unless it is that phrase.
"""

import re
import asyncio
import logging
from collections.abc import Callable, Awaitable

import numpy as np
from numpy.typing import NDArray

from reachy_home.activity_log import activity
from reachy_home.people.client import IdentityError
from reachy_home.people.utterance import UtteranceRecorder, encode_wav


logger = logging.getLogger(__name__)

# "Reachy" as speech recognition hears it: Reachy, Reachie, Richie, Ritchie, Ricky, Ricci, Rikki, Rechie, Reggie, Vicky.
_NAME = r"[rv](?:ea|ee|e|i)(?:tch|ch|cc|ck|kk|gg|c|k|g)(?:ie|ey|y|i|ee|e)"
_WAKE_PHRASE = re.compile(
    rf"\b{_NAME}(?: (?:mini|minnie|many))? (?:please )?(?:disable|disabled|dis able|this able) (?:the )?"
    r"(?:quiet|quite|quiets) (?:mode|mood|mod|modes)\b"
)


def is_wake_phrase(transcript: str) -> bool:
    """Whether ``transcript`` says "Reachy, disable quiet mode", however the name and words were misheard."""
    return _WAKE_PHRASE.search(" ".join(re.findall(r"[a-z]+", transcript.lower()))) is not None


class QuietMode:
    """Whether the robot is quiet, who to tell when that changes, and the ear for the wake phrase meanwhile."""

    def __init__(self, transcribe: Callable[[bytes], Awaitable[str]]) -> None:
        """Start talking; while quiet, hear the wake phrase through ``transcribe`` (WAV in, text out)."""
        self.enabled = False
        self._transcribe = transcribe
        self._listeners: list[Callable[[bool], None]] = []
        self._recorder = UtteranceRecorder(self._on_utterance)
        self._checking: asyncio.Task[None] | None = None

    def listen(self, listener: Callable[[bool], None]) -> None:
        """Call ``listener`` with the new state on every change, on the thread that changed it."""
        self._listeners.append(listener)

    def set(self, enabled: bool, by: str) -> None:
        """Turn quiet mode on or off; ``by`` says what asked, for the activity log."""
        if enabled == self.enabled:
            return
        self.enabled = enabled
        activity.note("quiet", f"quiet mode {'on' if enabled else 'off'} ({by})")
        for listener in self._listeners:
            listener(enabled)

    def hear(self, rate: int, frame: NDArray[np.int16], listening: bool, speaking: bool) -> None:
        """Take one mono microphone frame while quiet, on the conversation's event loop."""
        self._recorder.feed(rate, frame, listening, speaking)

    def _on_utterance(self, rate: int, samples: NDArray[np.int16]) -> None:
        # One at a time: an utterance arriving while the last is still checked is dropped like any other.
        if self._checking is None or self._checking.done():
            self._checking = asyncio.get_running_loop().create_task(self._check(encode_wav(rate, samples)))

    async def _check(self, wav: bytes) -> None:
        try:
            heard = await self._transcribe(wav)
        except IdentityError as e:
            logger.warning("Quiet mode: could not transcribe an utterance to listen for the wake phrase: %s", e)
            return
        if self.enabled and is_wake_phrase(heard):
            self.set(False, "wake phrase")
