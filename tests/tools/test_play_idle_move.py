from pathlib import Path
from unittest.mock import MagicMock

import pytest

import reachy_home.tools.play_idle_move as play_idle_move_mod
from reachy_home.config import config
from reachy_home.idle_moves import IDLE_MOVE_NAMES
from reachy_home.idle_moves.base import IdleMove, SoundCue
from reachy_home.tools.core_tools import ToolDependencies


class FakeIdleMove(IdleMove):
    """A short move with two sounds."""

    duration = 0.05
    sound_cues = (SoundCue(at_s=0.0, path=Path("first.wav")), SoundCue(at_s=0.02, path=Path("second.wav")))

    def evaluate(self, t: float) -> None:
        """Never sampled here."""


@pytest.fixture
def deps(monkeypatch: pytest.MonkeyPatch) -> ToolDependencies:
    """Tool deps with a pool of one fake yawn."""
    monkeypatch.setattr(play_idle_move_mod, "idle_moves", lambda: {"yawning": FakeIdleMove()})
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


@pytest.mark.asyncio
async def test_queues_the_move_and_plays_its_sounds_in_order(deps: ToolDependencies) -> None:
    """The move is queued once and each of its sounds starts on the robot, in cue order."""
    result = await play_idle_move_mod.PlayIdleMove()(deps, move="yawning")

    assert result == {"status": "played", "move": "yawning"}
    deps.movement_manager.queue_move.assert_called_once()
    played = [call.args[0] for call in deps.reachy_mini.media.play_sound.call_args_list]
    assert played == ["first.wav", "second.wav"]


@pytest.mark.asyncio
async def test_unknown_move_is_an_error_and_moves_nothing(deps: ToolDependencies) -> None:
    """A move missing from the loaded pool is reported, not played."""
    result = await play_idle_move_mod.PlayIdleMove()(deps, move="sneezing")

    assert "error" in result
    deps.movement_manager.queue_move.assert_not_called()
    deps.reachy_mini.media.play_sound.assert_not_called()


@pytest.mark.asyncio
async def test_random_move_follows_the_saved_weights(deps: ToolDependencies, monkeypatch: pytest.MonkeyPatch) -> None:
    """With every other move's weight at 0, a random idle move is always the one left."""
    monkeypatch.setattr(config, "IDLE_MOVE_WEIGHTS", {**dict.fromkeys(IDLE_MOVE_NAMES, 0.0), "yawning": 0.5})

    for _ in range(20):
        assert (await play_idle_move_mod.PlayIdleMove()(deps))["move"] == "yawning"
