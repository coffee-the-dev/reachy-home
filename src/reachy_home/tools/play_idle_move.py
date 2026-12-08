import time
import random
import asyncio
import logging
from typing import Any

from reachy_home.idle_moves import IDLE_MOVE_NAMES, idle_moves
from reachy_home.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

# A sneeze is a surprise, not a habit: about 1 random idle move in 40 instead of 1 in 9.
_RANDOM_WEIGHTS = [0.2 if name == "sneezing" else 1.0 for name in IDLE_MOVE_NAMES]


class PlayIdleMove(Tool):
    """Play one of reachy_alive's idle moves with its sounds."""

    name = "play_idle_move"
    description = (
        "Play a small idle animation with its sounds: a yawn, a stretch, a sneeze, hiccups or a quiet mood. "
        "Omit move for a random one."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "move": {"type": "string", "enum": list(IDLE_MOVE_NAMES), "description": "Idle move; omit for random."},
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Queue the move, then start each of its sounds on cue."""
        move_name = kwargs.get("move") or random.choices(IDLE_MOVE_NAMES, weights=_RANDOM_WEIGHTS)[0]
        logger.info("Tool call: play_idle_move move=%s", move_name)
        try:
            moves = await asyncio.to_thread(idle_moves)
        except Exception as e:
            logger.error("Idle moves not available: %s", e)
            return {"error": f"Idle moves not available: {e}"}
        move = moves.get(move_name)
        if move is None:
            return {"error": f"Unknown idle move '{move_name}'. Available: {list(moves)}"}

        move.draw_variations()
        deps.movement_manager.queue_move(move)
        # Cues are timed from the queueing: an idle robot only breathes, which the move preempts on the next tick.
        started_at = time.monotonic()
        for cue in move.sound_cues:
            await asyncio.sleep(max(0.0, started_at + cue.at_s - time.monotonic()))
            await asyncio.to_thread(deps.reachy_mini.media.play_sound, str(cue.path))
        return {"status": "played", "move": move_name}
