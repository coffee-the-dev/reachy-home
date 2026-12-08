"""reachy_alive's idle moves: a coded yawn and stretch, a part-recorded sneeze, recorded hiccups and moods.

Ported from reachy_alive (https://huggingface.co/spaces/HTurlet15/reachy_alive, Apache-2.0), sounds included.
"""

import functools

from reachy_home.config import config
from reachy_home.idle_moves.base import IdleMove, LibraryMove
from reachy_home.idle_moves.yawning import Yawning
from reachy_home.dance_emotion_moves import emotions_library, load_public_recorded_moves
from reachy_home.idle_moves.sneezing import Sneezing
from reachy_home.idle_moves.stretching import Stretching


REACHY_ALIVE_DATASET = "HTurlet15/reachy-alive"
# Recorded by Pollen. Excludes waiting, mini-deep-sleep and toc-toc-toc, which wedge the IK solver
# (pollen-robotics/reachy_mini#1417).
POLLEN_MOVES = ("boredom1", "tired1", "serenity1", "curious1", "lonely1")
# Recorded by hand in Marionette for reachy_alive.
MARIONETTE_MOVES = ("hiccup-full",)
IDLE_MOVE_NAMES = ("yawning", "stretching", "sneezing", *MARIONETTE_MOVES, *POLLEN_MOVES)
# Relative chances of a random idle move, changed in Settings → Movement; a sneeze is a surprise, not a habit.
DEFAULT_IDLE_MOVE_WEIGHTS = {**dict.fromkeys(IDLE_MOVE_NAMES, 1.0), "sneezing": 0.2}
MAX_IDLE_MOVE_WEIGHT = 10.0


def idle_move_weights() -> dict[str, float]:
    """Return every idle move's chance weight: the saved ones over the defaults."""
    return {name: config.IDLE_MOVE_WEIGHTS.get(name, weight) for name, weight in DEFAULT_IDLE_MOVE_WEIGHTS.items()}


@functools.cache
def idle_moves() -> dict[str, IdleMove]:
    """Return every idle move by name; the first call downloads the two recorded-move datasets."""
    alive_recordings = load_public_recorded_moves(REACHY_ALIVE_DATASET)
    pollen_emotions = emotions_library()
    moves: list[IdleMove] = [
        Yawning(),
        Stretching(),
        Sneezing(alive_recordings),
        *(LibraryMove(name, alive_recordings) for name in MARIONETTE_MOVES),
        *(LibraryMove(name, pollen_emotions) for name in POLLEN_MOVES),
    ]
    return {move.name: move for move in moves}
