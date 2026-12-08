import wave

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.idle_moves.base import NEUTRAL_ANTENNAS_RAD, PhasedMove
from reachy_mini_conversation_app.idle_moves.yawning import Yawning
from reachy_mini_conversation_app.idle_moves.stretching import Stretching


@pytest.mark.parametrize("move", [Yawning(), Stretching()], ids=lambda move: move.name)
def test_sounds_are_bundled_and_play_in_order_within_the_move(move: PhasedMove) -> None:
    """Every cued sound ships with the package, starts after the previous one and ends before the move does."""
    starts = [cue.at_s for cue in move.sound_cues]
    assert starts == sorted(starts)
    for cue in move.sound_cues:
        with wave.open(str(cue.path)) as sound:
            assert cue.at_s + sound.getnframes() / sound.getframerate() <= move.duration + 1e-9


def test_stretch_starts_and_ends_at_rest() -> None:
    """The stretch leaves breathing and returns to it at the neutral pose, so neither handover jumps."""
    move = Stretching()
    for t in (0.0, move.duration):
        head, antennas, body_yaw = move.evaluate(t)
        np.testing.assert_allclose(head, create_head_pose(), atol=1e-9)
        np.testing.assert_allclose(antennas, NEUTRAL_ANTENNAS_RAD)
        assert body_yaw == 0.0
