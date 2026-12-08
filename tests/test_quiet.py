import time
import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from reachy_home.quiet import QuietMode, is_wake_phrase
from reachy_home.activity_log import activity
from reachy_home.people.client import IdentityError
from reachy_home.tools.core_tools import ToolDependencies
from reachy_home.tools.quiet_mode import QuietModeTool


RATE = 16000
FRAME = np.full(1600, 1000, dtype=np.int16)


@pytest.mark.parametrize(
    "heard",
    [
        "Reachy: disable quiet mode",
        "Ricky, disable quiet mode.",
        "Hey Ricci, disable the quiet mode!",
        "Richie disabled quite mode",
        "Reachy Mini, disable quiet mode",
        "Rechie, disable quiet mood",
        "Vicky disable quiet mode",
        "Ritchie, please disable quiet mode",
    ],
)
def test_the_wake_phrase_is_heard_however_the_name_was_misheard(heard: str) -> None:
    """Speech recognition rarely spells "Reachy" right; the phrase must still end quiet mode."""
    assert is_wake_phrase(heard)


@pytest.mark.parametrize(
    "heard",
    ["disable quiet mode", "Reachy, enable quiet mode", "Ricky is being quiet", "I like quiet mode, Reachy"],
)
def test_other_speech_never_ends_quiet_mode(heard: str) -> None:
    """Without the name, or with other words, quiet mode stays on."""
    assert not is_wake_phrase(heard)


async def _say(quiet: QuietMode) -> None:
    """Speak for 1.5 s, stop, and let the check finish."""
    for _ in range(15):
        quiet.hear(RATE, FRAME, True, False)
    quiet.hear(RATE, FRAME, False, False)
    await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))


@pytest.mark.asyncio
async def test_only_the_wake_phrase_ends_quiet_mode_and_changes_are_announced() -> None:
    """Each utterance is checked for the phrase; anything else leaves quiet mode on, and both changes are noted."""
    started = time.time()
    transcribe = AsyncMock(side_effect=["Oscar is playing a game", "Ricky, disable quiet mode"])
    quiet = QuietMode(transcribe)
    changes: list[bool] = []
    quiet.listen(changes.append)
    quiet.set(True, "the page")

    await _say(quiet)
    assert quiet.enabled
    await _say(quiet)

    assert not quiet.enabled
    assert changes == [True, False]
    notes = [e["text"] for e in activity.recent() if e["kind"] == "quiet" and e["at"] >= started]
    assert notes == ["quiet mode on (the page)", "quiet mode off (wake phrase)"]


@pytest.mark.asyncio
async def test_an_unreachable_recogniser_keeps_quiet_mode_on() -> None:
    """A failed transcription is logged, not raised, and the robot stays quiet."""
    quiet = QuietMode(AsyncMock(side_effect=IdentityError("down")))
    quiet.set(True, "the page")

    await _say(quiet)

    assert quiet.enabled


@pytest.mark.asyncio
async def test_the_tool_turns_quiet_mode_on() -> None:
    """Asked to be quiet, the model calls quiet_mode and quiet mode is on."""
    quiet = QuietMode(AsyncMock())
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), quiet=quiet)

    result = await QuietModeTool()(deps)

    assert quiet.enabled
    assert "disable quiet mode" in result["status"]
