"""Coded yawn: rise, hold, exhale back to neutral, shake off sleep."""

import numpy as np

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


class Yawning(PhasedMove):
    """The head rises, holds, eases back down, then shakes."""

    PHASE_SOUNDS = {"rise": "inhale.wav", "hold": None, "exhale": "exhale.wav", "shake": "shake.wav"}
    SILENT_PHASE_DURATIONS_S = {"hold": 0.7}
    PHASE_PADDING_S = {"rise": 0.5, "exhale": 0.6}

    RISE_PITCH_DEG = -20.0
    ANTENNA_AT_NEUTRAL_RAD = NEUTRAL_ANTENNAS_RAD[0]
    ANTENNA_LOWERED_RAD = -1.0
    SHAKE_YAW_AMPLITUDE_DEG = 12.5
    SHAKE_HALF_PERIOD_S = 0.1

    def _pose_at(self, phase: str, p: float, elapsed_s: float) -> Pose:
        if phase == "rise":
            pitch = interpolate(0.0, self.RISE_PITCH_DEG, p)
            antenna = interpolate(self.ANTENNA_AT_NEUTRAL_RAD, self.ANTENNA_LOWERED_RAD, p)
        elif phase == "hold":
            pitch, antenna = self.RISE_PITCH_DEG, self.ANTENNA_LOWERED_RAD
        elif phase == "exhale":
            pitch = interpolate(self.RISE_PITCH_DEG, 0.0, p)
            antenna = interpolate(self.ANTENNA_LOWERED_RAD, self.ANTENNA_AT_NEUTRAL_RAD, p)
        else:
            # Only the head shakes: the body stays facing forward.
            yaw = alternating_sign(elapsed_s, self.SHAKE_HALF_PERIOD_S) * self.SHAKE_YAW_AMPLITUDE_DEG
            head = create_head_pose(yaw=yaw, degrees=True)
            return head, np.array(NEUTRAL_ANTENNAS_RAD), NEUTRAL_BODY_YAW_RAD
        return create_head_pose(pitch=pitch, degrees=True), mirrored_antennas(antenna), NEUTRAL_BODY_YAW_RAD
