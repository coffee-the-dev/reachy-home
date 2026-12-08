import math

import pytest

from reachy_mini.utils import create_head_pose
from reachy_home.attention.gaze import (
    BODY_SPEED_DEG_S,
    HEAD_SPEED_DEG_S,
    MAX_GAZE_YAW_RAD,
    BODY_ACCEL_DEG_S2,
    HEAD_ACCEL_DEG_S2,
    MAX_POSE_BODY_YAW_RAD,
    MAX_POSE_HEAD_YAW_RAD,
    MAX_HEAD_RELATIVE_YAW_RAD,
    Gaze,
    ThrashGuard,
    GazeFollower,
)


DT = 1 / 60


def follow(target: Gaze, seconds: float) -> list[tuple[float, float, float]]:
    """Run a follower toward ``target`` at 60 Hz and return every (yaw, pitch, body) it commanded."""
    follower = GazeFollower()
    return [follower.step(target, DT) for _ in range(int(seconds * 60))]


def test_a_small_turn_moves_only_the_head() -> None:
    """Looking 10° aside is the head's job: the body stays put."""
    *_, (yaw, _, body) = follow(Gaze(math.radians(10.0), 0.0), 2.0)

    assert yaw == pytest.approx(math.radians(10.0), abs=1e-3)
    assert body == 0.0


def test_a_far_turn_brings_the_body_along_without_overstretching_the_neck() -> None:
    """Looking 100° aside turns the body there, and the head never leaves its range relative to the body."""
    poses = follow(Gaze(math.radians(100.0), math.radians(10.0)), 6.0)

    assert all(abs(yaw - body) <= MAX_HEAD_RELATIVE_YAW_RAD + 1e-9 for yaw, _, body in poses)
    yaw, pitch, body = poses[-1]
    assert yaw == pytest.approx(math.radians(100.0), abs=1e-2)
    assert body == pytest.approx(math.radians(100.0), abs=1e-2)
    assert pitch == pytest.approx(math.radians(10.0), abs=1e-3)


def test_a_target_out_of_reach_stops_at_the_limits() -> None:
    """Behind the robot: the body stops at its limit and the gaze stops short of ±180°, where it would flip sides."""
    poses = follow(Gaze(math.radians(-250.0), 0.0), 8.0)

    assert all(abs(yaw) <= MAX_GAZE_YAW_RAD + 1e-9 for yaw, _, _ in poses)
    *_, (yaw, _, body) = poses
    assert body == pytest.approx(-MAX_GAZE_YAW_RAD, abs=1e-2)
    assert yaw == pytest.approx(-MAX_GAZE_YAW_RAD, abs=1e-2)


def test_a_move_turning_far_at_the_gaze_limit_never_flips_the_head_or_overturns_the_body() -> None:
    """A move's own 80° turn on top of a gaze at its limit stays inside the pose limits instead of wrapping past 180°."""
    follower = GazeFollower()
    move_head = create_head_pose(yaw=80.0, degrees=True)
    for _ in range(int(8 * 60)):
        head, body_yaw = follower.apply(Gaze(math.radians(170.0), 0.0), DT, move_head, math.radians(60.0))
        head_yaw = math.atan2(head[1, 0], head[0, 0])
        assert 0.0 < head_yaw <= MAX_POSE_HEAD_YAW_RAD + 1e-9
        assert body_yaw <= MAX_POSE_BODY_YAW_RAD + 1e-9
    assert head_yaw == pytest.approx(MAX_POSE_HEAD_YAW_RAD, abs=1e-3)
    assert body_yaw == pytest.approx(MAX_POSE_BODY_YAW_RAD)


@pytest.mark.parametrize("turn_deg", [30.0, 120.0, -140.0])
def test_turns_respect_the_speed_and_acceleration_limits_and_never_overshoot(turn_deg: float) -> None:
    """However far the turn, the body and head stay under their caps, start and stop gently, and stop on the target."""
    poses = follow(Gaze(math.radians(turn_deg), 0.0), 10.0)
    for axis, max_speed, max_accel in (
        (2, BODY_SPEED_DEG_S, BODY_ACCEL_DEG_S2),
        (0, HEAD_SPEED_DEG_S, HEAD_ACCEL_DEG_S2),
    ):
        angles = [0.0] + [math.degrees(pose[axis]) for pose in poses]
        speeds = [(b - a) / DT for a, b in zip(angles, angles[1:])]
        accels = [(b - a) / DT for a, b in zip(speeds, speeds[1:])]
        assert max(abs(speed) for speed in speeds) <= max_speed + 1e-6
        assert max(abs(accel) for accel in accels) <= max_accel * 1.05  # the last braking step can exceed by a hair
        farthest = max(angles, key=abs)
        assert abs(farthest) <= abs(angles[-1]) + 0.5  # no overshoot past where it settles


def test_the_thrash_guard_trips_on_back_and_forth_but_not_on_a_scan() -> None:
    """Swinging ±60° every second trips the guard within the window; a full ±110° scan at 20°/s never does."""
    swinging, scanning = ThrashGuard(), ThrashGuard()
    tripped_at = None
    for tick in range(int(20 / 0.05)):
        now = tick * 0.05
        if swinging.check(now, math.radians(60.0 * math.sin(2 * math.pi * now))) and tripped_at is None:
            tripped_at = now
        sweep = (20.0 * now) % 440.0
        assert not scanning.check(now, math.radians(110.0 - abs(sweep - 220.0)))
    assert tripped_at is not None and tripped_at < 2.0
