"""Where the robot looks, eased into motion: the head turns first, the body follows once the head is turned far."""

import math
from typing import Any
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini.utils import create_head_pose


# Mechanical limits are 160° for the body and 65° for the head relative to it; stay inside both.
MAX_HEAD_RELATIVE_YAW_RAD = math.radians(55.0)
MAX_PITCH_RAD = math.radians(30.0)
MAX_BODY_YAW_RAD = math.radians(150.0)
# Every commanded head stays this short of ±180° and within MAX_POSE_HEAD_RELATIVE_YAW_RAD of the body. Past 180° a head
# pose reads as facing the other side, and the daemon's automatic body yaw (on by default; any client can switch it on)
# swings the body round the long way to keep the neck in range: in simulation 150° to -121° at 2200°/s, and on the robot
# it knocked it over. Inside these limits a pose means the same with automatic body yaw on or off.
MAX_POSE_HEAD_YAW_RAD = math.radians(170.0)
MAX_POSE_HEAD_RELATIVE_YAW_RAD = math.radians(60.0)
MAX_POSE_BODY_YAW_RAD = MAX_BODY_YAW_RAD
# Where attention may look: all round but the 20° straight behind, which the camera still covers.
MAX_GAZE_YAW_RAD = MAX_POSE_HEAD_YAW_RAD
# A target this little past reach is watched from the limit, which the camera still covers; further, the gaze goes
# round the other way to it.
PAST_REACH_SLACK_RAD = math.radians(30.0)
# The body starts following once the head is turned this far from it, then keeps following until it settles.
BODY_DEADBAND_RAD = math.radians(20.0)
BODY_SETTLED_RAD = math.radians(1.0)
# Motion limits, in degrees per second and per second squared. The body is heavy and carries everything: it turns
# slowly and starts and stops gently, so a turn can neither tip the robot over nor jolt it.
HEAD_SPEED_DEG_S, HEAD_ACCEL_DEG_S2 = 100.0, 400.0
PITCH_SPEED_DEG_S, PITCH_ACCEL_DEG_S2 = 60.0, 300.0
BODY_SPEED_DEG_S, BODY_ACCEL_DEG_S2 = 45.0, 90.0
# More body travel than this within the window is thrashing, whatever caused it: a scan covers about 120°.
THRASH_WINDOW_S = 6.0
THRASH_TRAVEL_DEG = 270.0


@dataclass(frozen=True)
class Gaze:
    """A world direction: yaw left-positive, pitch down-positive, in radians."""

    yaw: float
    pitch: float


@dataclass
class _Axis:
    """A critically damped spring with speed and acceleration caps that brakes in time: it never overshoots."""

    stiffness: float  # natural frequency, rad/s
    max_speed: float  # rad/s
    max_accel: float  # rad/s²
    position: float = 0.0
    speed: float = 0.0

    def step(self, target: float, dt: float) -> float:
        error = target - self.position
        spring = self.stiffness**2 * error - 2.0 * self.stiffness * self.speed
        accel = float(np.clip(spring, -self.max_accel, self.max_accel))
        speed = float(np.clip(self.speed + accel * dt, -self.max_speed, self.max_speed))
        # Never faster than it can still stop in the distance left, at the acceleration cap.
        stopping = math.sqrt(2.0 * self.max_accel * abs(error))
        if speed * error > 0 and abs(speed) > stopping:
            speed = math.copysign(stopping, speed)
        self.speed = speed
        self.position += speed * dt
        return self.position


class GazeFollower:
    """Turn a gaze target into a head rotation and a body yaw, both eased; ``None`` returns to straight ahead."""

    def __init__(self) -> None:
        """Start looking straight ahead."""
        self._yaw = _Axis(4.0, math.radians(HEAD_SPEED_DEG_S), math.radians(HEAD_ACCEL_DEG_S2))
        self._pitch = _Axis(4.0, math.radians(PITCH_SPEED_DEG_S), math.radians(PITCH_ACCEL_DEG_S2))
        self._body = _Axis(2.0, math.radians(BODY_SPEED_DEG_S), math.radians(BODY_ACCEL_DEG_S2))
        self._body_target = 0.0
        self._target_yaw = 0.0

    def _resolve(self, yaw: float) -> float:
        """Return the turn toward ``yaw`` (a direction, any multiple of 360° off) nearest the last target, in reach."""
        # Targets arrive wrapped to ±180°: following the same turn on through straight behind, instead of jumping to
        # the other side's equivalent, keeps the gaze moving continuously round the back.
        nearest = self._target_yaw + math.remainder(yaw - self._target_yaw, math.tau)
        if abs(nearest) <= MAX_GAZE_YAW_RAD:
            return nearest
        if abs(nearest) - MAX_GAZE_YAW_RAD <= PAST_REACH_SLACK_RAD:
            return math.copysign(MAX_GAZE_YAW_RAD, nearest)
        return nearest - math.copysign(math.tau, nearest)

    def step(self, target: Gaze | None, dt: float) -> tuple[float, float, float]:
        """Advance ``dt`` seconds toward ``target``; return (gaze yaw, gaze pitch, body yaw) in radians."""
        target = target or Gaze(0.0, 0.0)
        target_yaw = self._target_yaw = self._resolve(target.yaw)
        body_target = float(np.clip(target_yaw, -MAX_BODY_YAW_RAD, MAX_BODY_YAW_RAD))
        following = abs(self._body_target - self._body.position) > BODY_SETTLED_RAD
        if following or abs(body_target - self._body_target) > BODY_DEADBAND_RAD:
            self._body_target = body_target
        body = self._body.step(self._body_target, dt)

        # Aim the head no further than the neck allows from where the body is, so it eases into the limit and is
        # carried along by the body instead of racing ahead and stopping dead against it.
        low, high = body - MAX_HEAD_RELATIVE_YAW_RAD, body + MAX_HEAD_RELATIVE_YAW_RAD
        yaw = self._yaw.step(float(np.clip(target_yaw, low, high)), dt)
        if not low <= yaw <= high:
            self._yaw.position, self._yaw.speed = float(np.clip(yaw, low, high)), self._body.speed
        pitch = self._pitch.step(float(np.clip(target.pitch, -MAX_PITCH_RAD, MAX_PITCH_RAD)), dt)
        return self._yaw.position, pitch, body

    def current(self) -> tuple[float, float, float]:
        """Return the last (gaze yaw, gaze pitch, body yaw) stepped to, in radians."""
        return self._yaw.position, self._pitch.position, self._body.position

    def apply(
        self, target: Gaze | None, dt: float, head: NDArray[np.floating[Any]], body_yaw: float
    ) -> tuple[NDArray[np.floating[Any]], float]:
        """Turn a move's head pose and body yaw toward the gaze, so the move plays relative to where it looks."""
        yaw, pitch, body = self.step(target, dt)
        body_yaw = float(np.clip(body_yaw + body, -MAX_POSE_BODY_YAW_RAD, MAX_POSE_BODY_YAW_RAD))
        # Give up as much of the gaze as the move's own turn needs to keep the head within the neck's reach of the body
        # and short of the flip.
        move_yaw = math.atan2(head[1, 0], head[0, 0])
        low = max(body_yaw - MAX_POSE_HEAD_RELATIVE_YAW_RAD, -MAX_POSE_HEAD_YAW_RAD)
        high = min(body_yaw + MAX_POSE_HEAD_RELATIVE_YAW_RAD, MAX_POSE_HEAD_YAW_RAD)
        yaw = float(np.clip(yaw + move_yaw, low, high)) - move_yaw
        return create_head_pose(pitch=pitch, yaw=yaw, degrees=False) @ head, body_yaw


class ThrashGuard:
    """Notice the body turning far more than any person or sound justifies: round and round, or back and forth."""

    def __init__(self) -> None:
        """Start with no motion seen."""
        self._moves: deque[tuple[float, float]] = deque()  # (time, distance turned since the previous sample)
        self._last: float | None = None
        self.travel_deg = 0.0

    def check(self, now: float, body_yaw: float) -> bool:
        """Record the body's yaw at ``now``; return True when its travel in the window exceeds the limit."""
        if self._last is not None:
            step = math.degrees(abs(body_yaw - self._last))
            self._moves.append((now, step))
            self.travel_deg += step
        self._last = body_yaw
        while self._moves and now - self._moves[0][0] > THRASH_WINDOW_S:
            self.travel_deg -= self._moves.popleft()[1]
        return self.travel_deg > THRASH_TRAVEL_DEG

    def reset(self) -> None:
        """Forget the motion seen, after the robot has been held still."""
        self._moves.clear()
        self.travel_deg = 0.0
