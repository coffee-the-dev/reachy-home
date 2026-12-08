from __future__ import annotations
from typing import Any

import reachy_mini_conversation_app.idle_policy as idle_policy_mod
from reachy_mini_conversation_app.tools.move_head import MoveHead
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies
from reachy_mini_conversation_app.tools.play_idle_move import PlayIdleMove


class FakeIdleTool(Tool):
    """Tool with an idle tool name but not the idle tool class."""

    _auto_register = False
    name = "play_idle_move"
    description = "Fake idle tool with the same public name."
    parameters_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Return a fake result."""
        return {"status": "fake"}


def test_choose_idle_tool_call_uses_registered_name_for_matching_class() -> None:
    """A matching idle class should use the registered tool instance name."""
    tool = PlayIdleMove()
    tool.name = "profile_play_idle_move"

    selected = idle_policy_mod.choose_idle_tool_call(
        ["profile_play_idle_move"],
        tool_registry={"profile_play_idle_move": tool},
    )

    assert selected == ("profile_play_idle_move", {})


def test_choose_idle_tool_call_rejects_same_name_with_unmatched_class() -> None:
    """A matching public name alone should not make a tool eligible."""
    selected = idle_policy_mod.choose_idle_tool_call(
        ["play_idle_move"],
        tool_registry={"play_idle_move": FakeIdleTool()},
    )

    assert selected is None


def test_choose_idle_tool_call_ignores_other_motion_tools() -> None:
    """Idle plays only reachy_alive's idle moves, never another motion tool the session offers."""
    selected = idle_policy_mod.choose_idle_tool_call(
        ["move_head"],
        tool_registry={"move_head": MoveHead()},
    )

    assert selected is None
