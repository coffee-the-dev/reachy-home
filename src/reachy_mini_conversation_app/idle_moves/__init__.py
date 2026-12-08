"""reachy_alive's idle moves: a coded yawn and stretch, a part-recorded sneeze, recorded hiccups and moods.

Ported from reachy_alive (https://huggingface.co/spaces/HTurlet15/reachy_alive, Apache-2.0), sounds included.
"""

import functools

from reachy_mini_conversation_app.idle_moves.base import IdleMove, LibraryMove
from reachy_mini_conversation_app.idle_moves.yawning import Yawning
from reachy_mini_conversation_app.dance_emotion_moves import emotions_library, load_public_recorded_moves
from reachy_mini_conversation_app.idle_moves.sneezing import Sneezing
from reachy_mini_conversation_app.idle_moves.stretching import Stretching


REACHY_ALIVE_DATASET = "HTurlet15/reachy-alive"
# Recorded by Pollen. Excludes waiting, mini-deep-sleep and toc-toc-toc, which wedge the IK solver
# (pollen-robotics/reachy_mini#1417).
POLLEN_MOVES = ("boredom1", "tired1", "serenity1", "curious1", "lonely1")
# Recorded by hand in Marionette for reachy_alive.
MARIONETTE_MOVES = ("hiccup-full",)
IDLE_MOVE_NAMES = ("yawning", "stretching", "sneezing", *MARIONETTE_MOVES, *POLLEN_MOVES)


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
