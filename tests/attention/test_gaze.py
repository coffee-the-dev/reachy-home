import math

import pytest

from reachy_mini_conversation_app.attention.gaze import (
    MAX_BODY_YAW_RAD,
    MAX_HEAD_RELATIVE_YAW_RAD,
    Gaze,
    GazeFollower,
)


def follow(target: Gaze, seconds: float) -> list[tuple[float, float, float]]:
    """Run a follower toward ``target`` at 60 Hz and return every (yaw, pitch, body) it commanded."""
    follower = GazeFollower()
    return [follower.step(target, 1 / 60) for _ in range(int(seconds * 60))]


def test_a_small_turn_moves_only_the_head() -> None:
    """Looking 10° aside is the head's job: the body stays put."""
    *_, (yaw, _, body) = follow(Gaze(math.radians(10.0), 0.0), 2.0)

    assert yaw == pytest.approx(math.radians(10.0), abs=1e-3)
    assert body == 0.0


def test_a_far_turn_brings_the_body_along_without_overstretching_the_neck() -> None:
    """Looking 100° aside turns the body there, and the head never leaves its range relative to the body."""
    poses = follow(Gaze(math.radians(100.0), math.radians(10.0)), 4.0)

    assert all(abs(yaw - body) <= MAX_HEAD_RELATIVE_YAW_RAD + 1e-9 for yaw, _, body in poses)
    yaw, pitch, body = poses[-1]
    assert yaw == pytest.approx(math.radians(100.0), abs=1e-2)
    assert body == pytest.approx(math.radians(100.0), abs=1e-2)
    assert pitch == pytest.approx(math.radians(10.0), abs=1e-3)


def test_a_target_out_of_reach_stops_at_the_limits() -> None:
    """Behind the robot: the body stops at its limit and the head looks as far as it can from there."""
    *_, (yaw, _, body) = follow(Gaze(math.radians(-250.0), 0.0), 6.0)

    assert body == pytest.approx(-MAX_BODY_YAW_RAD, abs=1e-2)
    assert yaw == pytest.approx(-MAX_BODY_YAW_RAD - MAX_HEAD_RELATIVE_YAW_RAD, abs=1e-2)
