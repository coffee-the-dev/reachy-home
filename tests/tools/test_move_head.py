import math
from unittest.mock import MagicMock

import pytest

from reachy_home.tools.move_head import LOOK_HOLD_S, MoveHead
from reachy_home.tools.core_tools import ToolDependencies
from reachy_home.dance_emotion_moves import GotoQueueMove


def _deps() -> ToolDependencies:
    reachy_mini = MagicMock()
    # get_current_joint_positions() -> (head_joints[7], antenna_joints[2]); body_yaw is
    # head_joints[0]. Distinct values below (0.05 vs 0.1/0.2) so a test can tell which
    # tuple start_body_yaw actually came from.
    reachy_mini.get_current_joint_positions.return_value = ([0.05, 0, 0, 0, 0, 0, 0], (0.1, 0.2))
    return ToolDependencies(reachy_mini=reachy_mini, movement_manager=MagicMock())


@pytest.mark.asyncio
async def test_move_head_rejects_non_string_direction() -> None:
    """A non-string direction is rejected without touching the robot."""
    result = await MoveHead()(_deps(), direction=42)
    assert result == {"error": "direction must be a string"}


@pytest.mark.asyncio
async def test_move_head_queues_goto_move() -> None:
    """A valid direction queues a GotoQueueMove and marks the robot moving."""
    deps = _deps()
    result = await MoveHead()(deps, direction="left")
    assert result == {"status": "looking left"}
    queued_move = deps.movement_manager.queue_move.call_args.args[0]
    assert isinstance(queued_move, GotoQueueMove)
    deps.movement_manager.set_moving_state.assert_called_once_with(deps.motion_duration_s)


@pytest.mark.asyncio
async def test_move_head_reads_body_yaw_from_head_joints() -> None:
    """start_body_yaw comes from the head-joints tuple, not the antenna-joints tuple."""
    deps = _deps()
    await MoveHead()(deps, direction="left")
    queued_move = deps.movement_manager.queue_move.call_args.args[0]
    assert queued_move.start_body_yaw == 0.05


@pytest.mark.asyncio
async def test_move_head_reports_robot_failure() -> None:
    """A robot read failure is returned as an error, not raised into the loop."""
    deps = _deps()
    deps.reachy_mini.get_current_head_pose.side_effect = RuntimeError("boom")
    result = await MoveHead()(deps, direction="up")
    assert "error" in result
    assert "RuntimeError" in result["error"]


@pytest.mark.asyncio
async def test_with_attention_a_look_turns_from_where_it_looks_and_holds() -> None:
    """Attention owns the gaze: the look is aimed through it, 40° left of the current gaze, level, and held."""
    deps = _deps()
    deps.attention = MagicMock()
    deps.movement_manager.gaze_state.return_value = (0.5, 0.2, 0.3)

    result = await MoveHead()(deps, direction="left")

    assert result == {"status": f"looking left for {LOOK_HOLD_S:.0f} s"}
    yaw, pitch, seconds = deps.attention.look.call_args.args
    assert (yaw, pitch, seconds) == (pytest.approx(0.5 + math.radians(40)), 0.0, LOOK_HOLD_S)
    deps.movement_manager.queue_move.assert_not_called()

    await MoveHead()(deps, direction="front")
    assert deps.attention.look.call_args.args == (0.0, 0.0, LOOK_HOLD_S)
