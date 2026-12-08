import time
import threading
from unittest.mock import MagicMock
from collections.abc import Callable

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import (
    REST_ANTENNAS,
    MOVE_BLEND_SECONDS,
    SETTLE_MAX_SECONDS,
    SETTLE_MIN_SECONDS,
    SettleMove,
    BreathingMove,
    MovementManager,
    LoopFrequencyStats,
    clone_full_body_pose,
)
from reachy_mini_conversation_app.attention.gaze import Gaze
from reachy_mini_conversation_app.dance_emotion_moves import GotoQueueMove


class _FakeMove:
    """Minimal non-emotion Move stub returning a fixed head pose."""

    def __init__(self, head: np.ndarray) -> None:
        self._head = head
        self.duration = 10.0

    def evaluate(self, t: float):
        return (self._head, np.array([0.0, 0.0]), 0.0)


def _wait_for(predicate: Callable[[], bool], timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_stop_can_skip_neutral_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sleep shutdown should stop the movement loop without undoing the sleep pose."""
    robot = MagicMock()
    manager = MovementManager(robot)
    started = threading.Event()

    def fake_working_loop() -> None:
        started.set()
        while not manager._stop_event.is_set():
            time.sleep(0.001)

    monkeypatch.setattr(manager, "working_loop", fake_working_loop)

    manager.start()
    assert started.wait(timeout=1.0)

    manager.stop(reset_to_neutral=False)

    assert manager._thread is None
    robot.goto_target.assert_not_called()


def test_listening_applies_immediately_and_preserves_queued_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Listening starts immediately, and rapid queued changes retain their order."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = ([0.0] * 6, [0.0, 0.0])
    manager = MovementManager(robot)
    monkeypatch.setattr(manager, "_now", lambda: 0.0)
    manager.set_listening(True)
    manager._poll_signals(0.0)
    assert manager.get_status()["is_listening"]
    assert manager._calculate_blended_antennas((0.7, -0.7)) == (0.0, 0.0)

    manager.set_listening(False)
    manager.set_listening(True)
    manager.set_listening(False)
    manager._poll_signals(0.0)
    assert not manager.get_status()["is_listening"]


def test_moves_play_relative_to_the_gaze() -> None:
    """A gaze turns every commanded pose toward it, and the body follows a far turn."""
    robot = MagicMock()
    manager = MovementManager(robot)
    manager.set_gaze(Gaze(yaw=0.6, pitch=0.0))

    def settled() -> bool:
        if not robot.set_target.called:
            return False
        kwargs = robot.set_target.call_args.kwargs
        head_yaw = np.arctan2(kwargs["head"][1, 0], kwargs["head"][0, 0])
        return abs(head_yaw - 0.6) < 0.02 and abs(kwargs["body_yaw"] - 0.6) < 0.02

    manager.start()
    try:
        assert _wait_for(settled, timeout=4.0)
    finally:
        manager.stop(reset_to_neutral=False)


def test_clone_full_body_pose_is_a_deep_copy() -> None:
    """Cloning a pose must not alias the head-pose array of the original."""
    head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    original = (head, (1.0, 2.0), 3.0)
    clone = clone_full_body_pose(original)
    head[0, 0] = 999.0
    assert clone[0][0, 0] != 999.0
    assert clone[1] == (1.0, 2.0)
    assert clone[2] == 3.0


def test_loop_frequency_stats_reset_keeps_last_potential() -> None:
    """Reset clears accumulators but preserves last/potential frequency."""
    stats = LoopFrequencyStats(mean=5.0, m2=2.0, min_freq=1.0, count=10, last_freq=59.0, potential_freq=61.0)
    stats.reset()
    assert stats.mean == 0.0
    assert stats.m2 == 0.0
    assert stats.count == 0
    assert stats.min_freq == float("inf")
    assert stats.last_freq == 59.0
    assert stats.potential_freq == 61.0


def test_breathing_move_interpolates_then_breathes() -> None:
    """Phase 1 starts at the given antennas; phase 2 keeps body yaw neutral."""
    move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        interpolation_start_antennas=(0.3, -0.3),
        interpolation_duration=1.0,
    )
    head_start, antennas_start, body_yaw_start = move.evaluate(0.0)
    assert head_start is not None
    np.testing.assert_allclose(antennas_start, [0.3, -0.3])
    assert body_yaw_start == 0.0

    head_breathe, antennas_breathe, body_yaw_breathe = move.evaluate(5.0)
    assert head_breathe is not None
    assert antennas_breathe is not None and antennas_breathe.shape == (2,)
    assert body_yaw_breathe == 0.0


def test_is_idle_reflects_listening_and_activity() -> None:
    """is_idle is False while listening and True once past the inactivity delay."""
    manager = MovementManager(MagicMock())

    manager._shared_is_listening = True
    assert manager.is_idle() is False

    manager._shared_is_listening = False
    manager._shared_last_activity_time = manager._now()
    assert manager.is_idle() is False

    manager._shared_last_activity_time = manager._now() - 10.0
    assert manager.is_idle() is True


def test_handle_command_queue_and_clear() -> None:
    """queue_move appends real moves, ignores bad payloads, and clear empties the queue."""
    manager = MovementManager(MagicMock())
    now = manager._now()
    move = GotoQueueMove(target_head_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True))

    manager._handle_command("queue_move", move, now)
    assert list(manager.move_queue) == [move]

    manager._handle_command("queue_move", "not-a-move", now)
    assert list(manager.move_queue) == [move]

    manager._handle_command("clear_queue", None, now)
    assert len(manager.move_queue) == 0
    assert manager.state.current_move is None


def test_gesture_yields_to_other_moves_and_cancels_alone() -> None:
    """A gesture never stacks on another move, and cancelling it leaves that move in place."""
    manager = MovementManager(MagicMock())
    now = manager._now()
    head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    gesture, dance = _FakeMove(head), _FakeMove(head)

    manager._handle_command("play_gesture", gesture, now)
    manager._manage_move_queue(now)
    assert manager.state.current_move is gesture

    manager._handle_command("queue_move", GotoQueueMove(target_head_pose=head), now)
    manager._handle_command("cancel_gesture", None, now)
    assert manager.state.current_move is None
    assert len(manager.move_queue) == 1

    manager.move_queue.clear()
    manager.state.current_move = dance
    manager._handle_command("play_gesture", gesture, now)
    assert len(manager.move_queue) == 0
    manager._handle_command("cancel_gesture", None, now)
    assert manager.state.current_move is dance


def _tilted_pose(pitch_degrees: float, antennas: tuple[float, float] = REST_ANTENNAS) -> tuple:
    return (create_head_pose(0, 0, 0, 0, pitch_degrees, 0, degrees=True), antennas, 0.0)


def test_settle_glides_to_rest_gently_in_a_time_that_grows_with_distance() -> None:
    """The glide starts at the held pose, ends at rest with no jolt, and takes longer the further it has to go."""
    small, large = SettleMove(_tilted_pose(12.0)), SettleMove(_tilted_pose(24.0, (2.4, -2.4)))

    assert SETTLE_MIN_SECONDS <= small.duration < large.duration <= SETTLE_MAX_SECONDS
    head, antennas, body_yaw = large.evaluate(0.0)
    np.testing.assert_allclose(head, _tilted_pose(24.0)[0], atol=1e-9)
    np.testing.assert_allclose(antennas, (2.4, -2.4))
    head, antennas, body_yaw = large.evaluate(large.duration)
    np.testing.assert_allclose(head, np.eye(4), atol=1e-9)
    np.testing.assert_allclose(antennas, REST_ANTENNAS)
    assert body_yaw == 0.0
    # Minimum jerk: nearly still just after starting and just before arriving.
    early = large.evaluate(0.02 * large.duration)[1]
    assert abs(early[0] - 2.4) < 0.01 * abs(2.4 - REST_ANTENNAS[0])
    assert SettleMove(_tilted_pose(0.0)).duration == 0.0


def test_listening_settles_a_held_pose_back_to_rest() -> None:
    """A gesture cut off by the user speaking glides back to rest, antennas included, instead of freezing mid-move."""
    manager = MovementManager(MagicMock())
    now = manager._now()
    manager._last_commanded_pose = manager._primary_pose = clone_full_body_pose(_tilted_pose(20.0, (1.5, -1.5)))
    manager._handle_command("set_listening", True, now)

    manager._update_primary_motion(now)
    settle = manager.state.current_move
    assert isinstance(settle, SettleMove)

    # Halfway: the head is between the held tilt and level, and the antennas follow the glide despite listening.
    head, antennas, _ = manager._get_primary_pose(now + settle.duration / 2)
    assert not np.allclose(head, np.eye(4), atol=1e-3)
    assert not np.allclose(head, _tilted_pose(20.0)[0], atol=1e-3)
    commanded = manager._calculate_blended_antennas(antennas)
    assert commanded == pytest.approx(tuple(antennas))
    assert REST_ANTENNAS[0] < commanded[0] < 1.5

    # The last tick of the glide reaches rest; after it, nothing glides again and the antennas stay frozen there.
    head, antennas, body_yaw = manager._get_primary_pose(now + settle.duration)
    manager._primary_pose = (head, antennas, body_yaw)
    manager._last_commanded_pose = (head, manager._calculate_blended_antennas(antennas), body_yaw)
    manager._update_primary_motion(now + settle.duration + 0.01)
    assert manager.state.current_move is None
    assert manager._calculate_blended_antennas((0.7, -0.7)) == pytest.approx(REST_ANTENNAS, abs=1e-6)


def test_settle_waits_for_listening_and_gives_way_to_any_move() -> None:
    """Nothing glides while the robot isn't listening, and a gesture or other move replaces a glide at once."""
    manager = MovementManager(MagicMock())
    now = manager._now()
    manager._last_commanded_pose = manager._primary_pose = clone_full_body_pose(_tilted_pose(20.0))
    manager._update_primary_motion(now)
    assert not isinstance(manager.state.current_move, SettleMove)

    manager.state.current_move = None
    manager.move_queue.clear()
    manager._handle_command("set_listening", True, now)
    manager._update_primary_motion(now)
    assert isinstance(manager.state.current_move, SettleMove)

    gesture = _FakeMove(create_head_pose(0, 0, 0, 0, 0, 0, degrees=True))
    manager._handle_command("play_gesture", gesture, now)
    manager._update_primary_motion(now + 0.1)
    assert manager.state.current_move is gesture


def test_a_new_move_starts_from_the_pose_the_robot_holds() -> None:
    """The head blends into a new move."""
    manager = MovementManager(MagicMock())
    held = create_head_pose(0, 0, 0, 0, 0, 30, degrees=True)
    manager.state.last_primary_pose = (held, (0.5, -0.5), 0.2)
    target = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    manager.move_queue.append(_FakeMove(target))

    start = manager._now()
    manager._manage_move_queue(start)
    head, antennas, body_yaw = manager._get_primary_pose(start)
    assert np.allclose(head, held)
    assert antennas == pytest.approx((0.5, -0.5))
    assert body_yaw == pytest.approx(0.2)

    head, _, body_yaw = manager._get_primary_pose(start + MOVE_BLEND_SECONDS / 2)
    assert not np.allclose(head, held) and not np.allclose(head, target)

    head, antennas, body_yaw = manager._get_primary_pose(start + MOVE_BLEND_SECONDS)
    assert np.allclose(head, target)
    assert antennas == pytest.approx((0.0, 0.0))
    assert body_yaw == pytest.approx(0.0)
