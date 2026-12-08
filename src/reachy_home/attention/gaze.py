"""Where the robot looks, eased into motion: the head turns first, the body follows once the head is turned far."""

import math
from typing import Any
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini.utils import create_head_pose


# Mechanical limits are 160° for the body and 65° for the head relative to it; stay inside both.
MAX_BODY_YAW_RAD = math.radians(150.0)
MAX_HEAD_RELATIVE_YAW_RAD = math.radians(55.0)
MAX_PITCH_RAD = math.radians(30.0)
# The body starts following once the head is turned this far from it, then keeps following until it settles.
BODY_DEADBAND_RAD = math.radians(20.0)
BODY_SETTLED_RAD = math.radians(1.0)


@dataclass(frozen=True)
class Gaze:
    """A world direction: yaw left-positive, pitch down-positive, in radians."""

    yaw: float
    pitch: float


@dataclass
class _Axis:
    """A critically damped spring with a speed cap: starts and stops smoothly, never overshoots."""

    stiffness: float  # natural frequency, rad/s
    max_speed: float
    position: float = 0.0
    speed: float = 0.0

    def step(self, target: float, dt: float) -> float:
        acceleration = self.stiffness**2 * (target - self.position) - 2.0 * self.stiffness * self.speed
        self.speed = float(np.clip(self.speed + acceleration * dt, -self.max_speed, self.max_speed))
        self.position += self.speed * dt
        return self.position


class GazeFollower:
    """Turn a gaze target into a head rotation and a body yaw, both eased; ``None`` returns to straight ahead."""

    def __init__(self) -> None:
        """Start looking straight ahead."""
        self._yaw = _Axis(stiffness=6.0, max_speed=2.5)
        self._pitch = _Axis(stiffness=6.0, max_speed=2.0)
        self._body = _Axis(stiffness=2.5, max_speed=1.2)
        self._body_target = 0.0

    def step(self, target: Gaze | None, dt: float) -> tuple[float, float, float]:
        """Advance ``dt`` seconds toward ``target``; return (gaze yaw, gaze pitch, body yaw) in radians."""
        target = target or Gaze(0.0, 0.0)
        reach = MAX_BODY_YAW_RAD + MAX_HEAD_RELATIVE_YAW_RAD
        target_yaw = float(np.clip(target.yaw, -reach, reach))
        following = abs(self._body_target - self._body.position) > BODY_SETTLED_RAD
        if following or abs(target_yaw - self._body_target) > BODY_DEADBAND_RAD:
            self._body_target = float(np.clip(target_yaw, -MAX_BODY_YAW_RAD, MAX_BODY_YAW_RAD))
        body = self._body.step(self._body_target, dt)

        yaw = self._yaw.step(target_yaw, dt)
        low, high = body - MAX_HEAD_RELATIVE_YAW_RAD, body + MAX_HEAD_RELATIVE_YAW_RAD
        if not low <= yaw <= high:
            self._yaw.position, self._yaw.speed = float(np.clip(yaw, low, high)), 0.0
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
        return create_head_pose(pitch=pitch, yaw=yaw, degrees=False) @ head, body_yaw + body
