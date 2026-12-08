import math

import pytest

from reachy_home.attention.gaze import Gaze
from reachy_home.attention.focus import (
    LOST_AFTER_S,
    SOUND_HOLD_S,
    SEARCH_TURN_RAD,
    Focus,
    Person,
)
from reachy_home.attention.settings import AttentionSettings


def person(yaw: float, track_id: int | None = 1, frame_x: float = 0.0) -> Person:
    """Return a person at ``yaw``, looked at level."""
    return Person(yaw=yaw, pitch=0.0, track_id=track_id, frame_x=frame_x)


def test_following_is_the_person_tracked_only_while_tracking() -> None:
    """The person followed, with their name, is available while tracking and gone once they are lost."""
    focus = Focus(AttentionSettings(), now=0.0)
    assert focus.following is None

    focus.update(0.0, [Person(0.3, 0.0, 1, 0.0, "Alex", 0.7)], None, busy=False)
    assert focus.following is not None and focus.following.name == "Alex"

    focus.update(LOST_AFTER_S + 0.1, None, None, busy=False)
    assert focus.following is None


def test_keeps_following_the_same_person_when_someone_else_is_nearer() -> None:
    """The tracked person stays the target across frames, even with another person closer to the gaze."""
    focus = Focus(AttentionSettings(), now=0.0)
    focus.update(0.0, [person(0.3, track_id=1)], None, busy=False)

    gaze = focus.update(0.1, [person(0.5, track_id=1), person(0.31, track_id=2)], None, busy=False)

    assert focus.mode == "tracking"
    assert gaze.yaw == pytest.approx(0.5)


def test_searches_further_the_way_someone_left_then_rests() -> None:
    """Someone walking out of the frame is followed past its edge, for search_s, then the gaze rests there."""
    focus = Focus(AttentionSettings(search_s=2.0), now=0.0)
    for step in range(5):  # walking left, toward the frame's left edge
        focus.update(step * 0.1, [person(0.2 + 0.05 * step, frame_x=0.2 * step)], None, busy=False)
    last_yaw = 0.4

    left_at = 0.4 + LOST_AFTER_S + 0.05
    gaze = focus.update(left_at, None, None, busy=False)
    assert focus.mode == "searching"
    assert gaze.yaw == pytest.approx(last_yaw + SEARCH_TURN_RAD)

    focus.update(left_at + 2.1, None, None, busy=False)
    assert focus.mode == "rest"


def test_waits_where_someone_vanished_mid_frame() -> None:
    """A still person who disappears in the middle of the frame is waited for where they were."""
    focus = Focus(AttentionSettings(), now=0.0)
    focus.update(0.0, [person(0.2)], None, busy=False)
    focus.update(0.1, [person(0.2)], None, busy=False)

    gaze = focus.update(0.1 + LOST_AFTER_S + 0.05, None, None, busy=False)

    assert focus.mode == "searching"
    assert gaze.yaw == pytest.approx(0.2)


def test_turns_to_a_sound_away_from_the_person_followed_and_takes_whoever_is_there() -> None:
    """A voice far from the followed person turns the gaze; only a person near the voice can take over."""
    focus = Focus(AttentionSettings(), now=0.0)
    focus.update(0.0, [person(0.0, track_id=1)], None, busy=False)

    gaze = focus.update(0.1, [person(0.0, track_id=1)], sound_yaw=1.2, busy=False)
    assert focus.mode == "sound"
    assert gaze.yaw == pytest.approx(1.2)

    gaze = focus.update(0.2, [person(0.0, track_id=1), person(1.1, track_id=2)], None, busy=False)
    assert focus.mode == "tracking"
    assert gaze.yaw == pytest.approx(1.1)


def test_a_sound_from_the_person_followed_keeps_following_them() -> None:
    """The person being followed talking does not pull the gaze toward the mic array's reading."""
    focus = Focus(AttentionSettings(), now=0.0)
    focus.update(0.0, [person(0.3)], None, busy=False)

    focus.update(0.1, None, sound_yaw=0.4, busy=False)

    assert focus.mode == "tracking"


def test_sound_with_nobody_there_returns_to_rest() -> None:
    """Nobody found toward a sound: after the hold the gaze rests there."""
    focus = Focus(AttentionSettings(), now=0.0)
    focus.update(0.0, None, sound_yaw=-0.8, busy=False)

    gaze = focus.update(SOUND_HOLD_S + 0.1, None, None, busy=False)

    assert focus.mode == "rest"
    assert gaze.yaw == pytest.approx(-0.8)


def test_idle_scan_pans_within_range_and_stops_for_a_person() -> None:
    """After the quiet spell the gaze pans back and forth inside the range; a person ends the scan."""
    settings = AttentionSettings(idle_scan_after_s=5.0, idle_scan_range_deg=40.0, idle_scan_speed_deg_s=40.0)
    focus = Focus(settings, now=0.0)
    yaws = []
    now = 0.0
    while now < 12.0:
        now += 0.05
        yaws.append(focus.update(now, None, None, busy=False).yaw)

    assert focus.mode == "scanning"
    limit = math.radians(40.0)
    assert max(yaws) == pytest.approx(limit) and min(yaws) == pytest.approx(-limit)
    assert all(abs(yaw) <= limit + 1e-9 for yaw in yaws)

    focus.update(now + 0.05, [person(0.1)], None, busy=False)
    assert focus.mode == "tracking"


def test_the_idle_scan_pauses_while_a_move_plays_and_resumes_after() -> None:
    """An emote or sneeze plays where the robot looks: the pan stops for it, then carries on from there."""
    focus = Focus(AttentionSettings(idle_scan_after_s=5.0, idle_scan_speed_deg_s=40.0), now=0.0)
    focus.update(6.0, None, None, busy=False)
    paused_at = focus.update(6.5, None, None, busy=False).yaw

    assert focus.update(8.0, None, None, busy=False, move_playing=True).yaw == paused_at
    assert focus.mode == "scanning"
    assert abs(focus.update(8.1, None, None, busy=False).yaw - paused_at) == pytest.approx(math.radians(40.0) * 0.1)


def test_conversation_keeps_the_idle_scan_away() -> None:
    """While the robot is in a conversation the scan does not start, and a running scan stops."""
    focus = Focus(AttentionSettings(idle_scan_after_s=5.0), now=0.0)
    focus.update(6.0, None, None, busy=False)
    assert focus.mode == "scanning"

    focus.update(6.1, None, None, busy=True)
    assert focus.mode == "rest"
    focus.update(10.0, None, None, busy=False)
    assert focus.mode == "rest"


def test_holding_ignores_people_and_sounds_then_rests_without_scanning_at_once() -> None:
    """After the thrash guard, the gaze stays put whatever happens, then rests with a fresh quiet timer."""
    focus = Focus(AttentionSettings(idle_scan_after_s=5.0), now=0.0)
    focus.hold(0.0, 5.0, Gaze(0.4, 0.0))

    gaze = focus.update(1.0, [person(-1.0)], sound_yaw=1.2, busy=False)
    assert focus.mode == "holding"
    assert gaze == Gaze(0.4, 0.0)

    focus.update(5.1, None, None, busy=False)
    assert focus.mode == "rest"
    focus.update(9.0, None, None, busy=False)
    assert focus.mode == "rest"
