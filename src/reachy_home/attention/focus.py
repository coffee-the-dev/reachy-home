"""What holds the robot's attention, tick by tick: a person, a sound, the search for someone who left, or nothing."""

import math
from dataclasses import dataclass

from reachy_home.attention.gaze import Gaze
from reachy_home.attention.settings import AttentionSettings


# A person unseen this long is lost: long enough to bridge a few missed frames.
LOST_AFTER_S = 0.6
# Searching for someone who left the frame, the gaze goes this much further their way.
SEARCH_TURN_RAD = math.radians(45.0)
# Someone leaving is heading out if they moved this fast, or was last seen this close to an edge (0 center, 1 edge).
LEAVING_SPEED_RAD_S = math.radians(8.0)
LEAVING_EDGE = 0.5
# A sound this far from the person being followed turns the head; nearer, it is taken to be them.
SOUND_SWITCH_RAD = math.radians(30.0)
SOUND_HOLD_S = 3.0
# While turning to a sound, only people this close to it can take over.
SOUND_CAPTURE_RAD = math.radians(35.0)
# With the idle scan off, the gaze drifts back to straight ahead after this long with nothing to look at.
RETURN_HOME_S = 30.0
_SPEED_SMOOTHING = 0.5


@dataclass(frozen=True)
class Person:
    """A person seen in one frame: where to look at them, which track they belong to, and where in the frame."""

    yaw: float
    pitch: float
    track_id: int | None
    # Horizontal position in the frame, -1 at its right edge to 1 at its left edge (yaw-like: left positive).
    frame_x: float
    # Who the detect service recognised by face, and how well; None when it did not.
    name: str | None = None
    name_score: float | None = None


def _angle_gap(a: float, b: float) -> float:
    return abs(math.remainder(a - b, math.tau))


class Focus:
    """Decide the gaze target from people seen, sounds heard and how long it has been quiet."""

    def __init__(self, settings: AttentionSettings, now: float) -> None:
        """Start at rest, looking straight ahead."""
        self.settings = settings
        self.mode = "rest"
        self._target = Gaze(0.0, 0.0)
        self._person: Person | None = None
        self._yaw_speed = 0.0
        self._seen_at = -math.inf
        self._sound_yaw = 0.0
        self._until = -math.inf
        self._active_at = now
        self._updated_at = now
        self._scan_direction = 1.0

    def update(
        self, now: float, people: list[Person] | None, sound_yaw: float | None, busy: bool, move_playing: bool = False
    ) -> Gaze:
        """Advance to ``now``; ``people`` is a new frame's detections (None if no new frame), ``busy`` a conversation."""
        dt, self._updated_at = now - self._updated_at, now
        if self.mode == "holding":
            if now < self._until:
                return self._target
            self.mode, self._active_at = "rest", now
        if people or sound_yaw is not None or busy:
            self._active_at = now

        if sound_yaw is not None and (
            self.mode != "tracking" or _angle_gap(sound_yaw, self._target.yaw) > SOUND_SWITCH_RAD
        ):
            self.mode, self._sound_yaw, self._until = "sound", sound_yaw, now + SOUND_HOLD_S
            self._target = Gaze(sound_yaw, 0.0)
            self._person = None

        if people:
            person = self._pick(people)
            if person is not None:
                self._follow(person, now)
                return self._target

        if self.mode == "tracking" and now - self._seen_at > LOST_AFTER_S:
            self._start_search(now)
        elif self.mode in ("searching", "sound") and now > self._until:
            self.mode = "rest"
        elif self.mode == "scanning" and busy:
            self.mode = "rest"

        settings = self.settings
        quiet_for = now - self._active_at
        if self.mode == "rest" and settings.idle_scan_enabled and quiet_for > settings.idle_scan_after_s:
            self.mode = "scanning"
            self._scan_direction = -1.0 if self._target.yaw > 0 else 1.0
        if self.mode == "scanning":
            # An emote or sneeze plays where the robot looks: the pan waits for it instead of dragging it sideways.
            if not move_playing:
                self._scan(dt)
        elif self.mode == "rest" and not settings.idle_scan_enabled and quiet_for > RETURN_HOME_S:
            self._target = Gaze(0.0, 0.0)
        return self._target

    @property
    def following(self) -> Person | None:
        """The person being followed as of the last frame, if any."""
        return self._person if self.mode == "tracking" else None

    def hold(self, now: float, seconds: float, at: Gaze) -> None:
        """Keep the gaze still at ``at`` for ``seconds``, ignoring everything seen and heard."""
        self.mode, self._target, self._until, self._person = "holding", at, now + seconds, None
        self._active_at = now

    def snapshot(self, now: float) -> dict[str, float | int | None]:
        """Return the target and the timers that drive the next change of mode, for diagnostics."""
        settings = self.settings
        quiet_for = now - self._active_at
        timed = self.mode in ("searching", "sound", "holding")
        waiting_to_scan = settings.idle_scan_enabled and self.mode == "rest"
        return {
            "target_yaw_deg": math.degrees(self._target.yaw),
            "target_pitch_deg": math.degrees(self._target.pitch),
            "track_id": self._person.track_id if self._person is not None else None,
            "person_speed_deg_s": math.degrees(self._yaw_speed),
            "mode_ends_in_s": max(0.0, self._until - now) if timed else None,
            "quiet_for_s": quiet_for,
            "scan_in_s": max(0.0, settings.idle_scan_after_s - quiet_for) if waiting_to_scan else None,
        }

    def _pick(self, people: list[Person]) -> Person | None:
        """Keep following the same track; otherwise take whoever is nearest where the robot looks (or listens)."""
        if self._person is not None and self._person.track_id is not None:
            for person in people:
                if person.track_id == self._person.track_id:
                    return person
        if self.mode == "sound":
            people = [person for person in people if _angle_gap(person.yaw, self._sound_yaw) <= SOUND_CAPTURE_RAD]
            if not people:
                return None
        return min(people, key=lambda person: _angle_gap(person.yaw, self._target.yaw))

    def _follow(self, person: Person, now: float) -> None:
        previous = self._person
        if previous is not None and previous.track_id == person.track_id and now > self._seen_at:
            speed = (person.yaw - previous.yaw) / (now - self._seen_at)
            self._yaw_speed += _SPEED_SMOOTHING * (speed - self._yaw_speed)
        elif previous is None or previous.track_id != person.track_id:
            self._yaw_speed = 0.0
        self.mode, self._person, self._seen_at = "tracking", person, now
        self._target = Gaze(person.yaw, person.pitch)

    def _start_search(self, now: float) -> None:
        """Keep turning the way they went, if they were heading out of the frame; otherwise wait where they were."""
        person = self._person
        direction = 0.0
        if abs(self._yaw_speed) > LEAVING_SPEED_RAD_S:
            direction = math.copysign(1.0, self._yaw_speed)
        elif person is not None and abs(person.frame_x) > LEAVING_EDGE:
            direction = math.copysign(1.0, person.frame_x)
        self._target = Gaze(self._target.yaw + direction * SEARCH_TURN_RAD, self._target.pitch)
        self.mode, self._until = "searching", now + self.settings.search_s

    def _scan(self, dt: float) -> None:
        """Pan the gaze back and forth across the scan range, level."""
        limit = math.radians(self.settings.idle_scan_range_deg)
        yaw = self._target.yaw + self._scan_direction * math.radians(self.settings.idle_scan_speed_deg_s) * dt
        if abs(yaw) >= limit:
            yaw = math.copysign(limit, yaw)
            self._scan_direction = -math.copysign(1.0, yaw)
        self._target = Gaze(yaw, 0.0)
