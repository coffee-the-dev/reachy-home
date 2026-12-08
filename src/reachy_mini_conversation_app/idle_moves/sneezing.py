"""Mixed sneeze: a head recorded in Marionette, with coded antennas that climb with each inhale and drop."""

import math
import random

from reachy_mini.motion.recorded_move import RecordedMoves
from reachy_mini_conversation_app.idle_moves.base import (
    NEUTRAL_ANTENNAS_RAD,
    RECORDING_END_MARGIN_S,
    Pose,
    PhasedMove,
    interpolate,
    alternating_sign,
    mirrored_antennas,
)


class Sneezing(PhasedMove):
    """Three building inhales, the sneeze, then relief."""

    RECORDING_NAME = "sneezing"
    PHASE_SOUNDS = {
        "inhale1": "inhale1.wav",
        "inhale2": "inhale2.wav",
        "inhale3": "inhale3.wav",
        "sneeze": "sneeze.wav",
        "relief": "relief.wav",
    }
    # The head was recorded against these paddings: change them only with a new recording.
    PHASE_PADDING_S = {"inhale1": 0.5, "inhale2": 0.5, "inhale3": 0.5, "sneeze": 0.5}
    INHALE_PHASES = ("inhale1", "inhale2", "inhale3")

    ANTENNA_AT_NEUTRAL_RAD = NEUTRAL_ANTENNAS_RAD[0]
    RISE_PER_INHALE_RAD = math.radians(5.0)
    RELAX_IN_SILENCE_RAD = math.radians(2.0)
    INHALE_SHAKE_AMPLITUDE_RAD = math.radians(5.0)
    INHALE_SHAKE_HALF_PERIOD_S = 0.02  # needs the pose updated at 50 Hz or more
    ANTENNA_SNEEZE_RAD = math.radians(-60.0)
    SNEEZE_ANGLE_VARIATION_RAD = math.radians(10.0)
    SNEEZE_DROP_DURATION_S = 0.06

    def __init__(self, library: RecordedMoves) -> None:
        """Load the head recording from ``library``."""
        super().__init__()
        self._recording = library.get(self.RECORDING_NAME)
        # Where, in each inhale's progress, its sound ends and its silence begins.
        self._silence_start_p = {
            phase: 1.0 - self.PHASE_PADDING_S[phase] / self._phase_duration(phase) for phase in self.INHALE_PHASES
        }
        self._sneeze_angle_rad = self.ANTENNA_SNEEZE_RAD

    def draw_variations(self) -> None:
        """Draw this play's sneeze angle."""
        variation = random.uniform(-self.SNEEZE_ANGLE_VARIATION_RAD, self.SNEEZE_ANGLE_VARIATION_RAD)
        self._sneeze_angle_rad = self.ANTENNA_SNEEZE_RAD + variation

    def _pose_at(self, phase: str, p: float, elapsed_s: float) -> Pose:
        head, _, body_yaw = self._recording.evaluate(min(elapsed_s, self._recording.duration - RECORDING_END_MARGIN_S))
        if phase in self.INHALE_PHASES:
            antenna = self._inhale_antenna(phase, p, elapsed_s)
        elif phase == "sneeze":
            antenna = self._sneeze_antenna(elapsed_s)
        else:
            antenna = interpolate(self._sneeze_angle_rad, self.ANTENNA_AT_NEUTRAL_RAD, p)
        return head, mirrored_antennas(antenna), body_yaw

    def _inhale_antenna(self, phase: str, p: float, elapsed_s: float) -> float:
        """Climb one step while shaking, then relax in the silence."""
        index = self.INHALE_PHASES.index(phase)
        top = self.ANTENNA_AT_NEUTRAL_RAD + (index + 1) * self.RISE_PER_INHALE_RAD
        silence_start_p = self._silence_start_p[phase]
        if p < silence_start_p:
            start = (
                self.ANTENNA_AT_NEUTRAL_RAD
                if index == 0
                else top - self.RISE_PER_INHALE_RAD - self.RELAX_IN_SILENCE_RAD
            )
            climb = interpolate(start, top, p / silence_start_p)
            shake = alternating_sign(elapsed_s, self.INHALE_SHAKE_HALF_PERIOD_S) * self.INHALE_SHAKE_AMPLITUDE_RAD
            return climb + shake
        relax = (p - silence_start_p) / (1.0 - silence_start_p)
        return interpolate(top, top - self.RELAX_IN_SILENCE_RAD, relax)

    def _sneeze_antenna(self, elapsed_s: float) -> float:
        """Drop at once to this play's sneeze angle, then hold."""
        drop = min((elapsed_s - self.phase_ends_s[self.INHALE_PHASES[-1]]) / self.SNEEZE_DROP_DURATION_S, 1.0)
        last_inhale_end = (
            self.ANTENNA_AT_NEUTRAL_RAD
            + len(self.INHALE_PHASES) * self.RISE_PER_INHALE_RAD
            - self.RELAX_IN_SILENCE_RAD
        )
        return interpolate(last_inhale_end, self._sneeze_angle_rad, drop)
