"""Coded stretch: crouch, rise, tremble at full extension, release."""

import math

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.idle_moves.base import (
    NEUTRAL_ANTENNAS_RAD,
    NEUTRAL_BODY_YAW_RAD,
    Pose,
    PhasedMove,
    interpolate,
    alternating_sign,
    mirrored_antennas,
)


class Stretching(PhasedMove):
    """The robot gathers down, extends, trembles, releases."""

    PHASE_SOUNDS = {"crouch": None, "rise": "rising.wav", "tremble": "stretching.wav", "release": "release.wav"}
    SILENT_PHASE_DURATIONS_S = {"crouch": 0.4}

    LOWER_PITCH_DEG = 20.0
    CROUCH_Z_MM = -8.0
    MAX_Z_MM = 15.0
    REACH_ROLL_DEG = 10.0
    TREMBLE_HALF_PERIOD_S = 0.02  # needs the pose updated at 50 Hz or more
    TREMBLE_Z_OSCILLATION_MM = 1.0
    TREMBLE_LOOK_UP_PITCH_DEG = -15.0
    ANTENNA_AT_NEUTRAL_RAD = NEUTRAL_ANTENNAS_RAD[0]
    ANTENNA_DOWN_RAD = math.radians(-55.0)
    ANTENNA_UP_RAD = math.radians(5.0)
    TREMBLE_ANTENNA_AMPLITUDE_RAD = math.radians(8.6)

    def _pose_at(self, phase: str, p: float, elapsed_s: float) -> Pose:
        if phase == "crouch":
            pitch = interpolate(0.0, self.LOWER_PITCH_DEG, p)
            z = interpolate(0.0, self.CROUCH_Z_MM, p)
            roll = 0.0
            antenna = interpolate(self.ANTENNA_AT_NEUTRAL_RAD, self.ANTENNA_DOWN_RAD, p)
        elif phase == "rise":
            pitch = interpolate(self.LOWER_PITCH_DEG, 0.0, p)
            z = interpolate(self.CROUCH_Z_MM, self.MAX_Z_MM, p)
            roll = interpolate(0.0, self.REACH_ROLL_DEG, p)
            antenna = interpolate(self.ANTENNA_DOWN_RAD, self.ANTENNA_UP_RAD, p)
        elif phase == "tremble":
            sign = alternating_sign(elapsed_s, self.TREMBLE_HALF_PERIOD_S)
            pitch = interpolate(0.0, self.TREMBLE_LOOK_UP_PITCH_DEG, p)
            z = self.MAX_Z_MM + sign * self.TREMBLE_Z_OSCILLATION_MM
            roll = self.REACH_ROLL_DEG
            antenna = self.ANTENNA_UP_RAD + sign * self.TREMBLE_ANTENNA_AMPLITUDE_RAD
        else:
            pitch = interpolate(self.TREMBLE_LOOK_UP_PITCH_DEG, 0.0, p)
            z = interpolate(self.MAX_Z_MM, 0.0, p)
            roll = interpolate(self.REACH_ROLL_DEG, 0.0, p)
            antenna = interpolate(self.ANTENNA_UP_RAD, self.ANTENNA_AT_NEUTRAL_RAD, p)
        head = create_head_pose(z=z, roll=roll, pitch=pitch, degrees=True, mm=True)
        return head, mirrored_antennas(antenna), NEUTRAL_BODY_YAW_RAD
