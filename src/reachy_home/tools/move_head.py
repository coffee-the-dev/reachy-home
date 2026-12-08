import math
import logging
from typing import Any, Dict, Tuple, Literal

from reachy_mini.utils import create_head_pose
from reachy_home.tools.core_tools import Tool, ToolDependencies
from reachy_home.dance_emotion_moves import GotoQueueMove


logger = logging.getLogger(__name__)

# A look asked for is held this long against faces and sounds: time to see it and talk about it.
LOOK_HOLD_S = 10.0

Direction = Literal["left", "right", "up", "down", "front"]


class MoveHead(Tool):
    """Move head in a given direction."""

    name = "move_head"
    description = (
        "Turn to look left, right, up, down or front, and keep looking there for about 10 seconds instead of "
        "following faces. Use it when asked to look at or toward something, then use the camera to see it."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["left", "right", "up", "down", "front"],
            },
        },
        "required": ["direction"],
    }

    # mapping: direction -> args for create_head_pose
    DELTAS: Dict[str, Tuple[int, int, int, int, int, int]] = {
        "left": (0, 0, 0, 0, 0, 40),
        "right": (0, 0, 0, 0, 0, -40),
        "up": (0, 0, 0, 0, -30, 0),
        "down": (0, 0, 0, 0, 30, 0),
        "front": (0, 0, 0, 0, 0, 0),
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Move head in a given direction."""
        direction_raw = kwargs.get("direction")
        if not isinstance(direction_raw, str):
            return {"error": "direction must be a string"}
        direction: Direction = direction_raw  # type: ignore[assignment]
        logger.info("Tool call: move_head direction=%s", direction)

        deltas = self.DELTAS.get(direction, self.DELTAS["front"])

        if deps.attention is not None:
            # Attention owns the gaze and would pull a queued move back to the face it follows: aim the gaze itself.
            yaw, pitch, _body = deps.movement_manager.gaze_state()
            if direction == "front":
                yaw, pitch = 0.0, 0.0
            else:
                yaw, pitch = yaw + math.radians(deltas[5]), math.radians(deltas[4])
            deps.attention.look(yaw, pitch, LOOK_HOLD_S)
            return {"status": f"looking {direction} for {LOOK_HOLD_S:.0f} s"}

        target = create_head_pose(*deltas, degrees=True)

        # Use new movement manager
        try:
            movement_manager = deps.movement_manager

            # Get current state for interpolation
            current_head_pose = deps.reachy_mini.get_current_head_pose()
            current_head_joints, current_antennas = deps.reachy_mini.get_current_joint_positions()

            # Create goto move
            goto_move = GotoQueueMove(
                target_head_pose=target,
                start_head_pose=current_head_pose,
                target_antennas=(0, 0),  # Reset antennas to default
                start_antennas=(
                    current_antennas[0],
                    current_antennas[1],
                ),  # Skip body_yaw
                target_body_yaw=0,  # Reset body yaw
                start_body_yaw=current_head_joints[0],  # body_yaw is first in joint positions
                duration=deps.motion_duration_s,
            )

            movement_manager.queue_move(goto_move)
            movement_manager.set_moving_state(deps.motion_duration_s)

            return {"status": f"looking {direction}"}

        except Exception as e:
            logger.error("move_head failed")
            return {"error": f"move_head failed: {type(e).__name__}: {e}"}
