import logging
from typing import Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class HeadTracking(Tool):
    """Start or stop following people the camera sees."""

    name = "head_tracking"
    description = (
        "Start or stop following the user with the head and body. "
        "Use when asked to follow, keep looking at, or stop following the user."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "enabled": {
                "type": "boolean",
                "description": "True to start following the user, false to stop.",
            },
        },
        "required": ["enabled"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Switch following on or off until the app restarts; Settings → Attention keeps the saved choice."""
        enabled = bool(kwargs.get("enabled", True))
        logger.info("Tool call: head_tracking enabled=%s", enabled)
        if deps.attention is None:
            return {"error": "attention is not running"}
        deps.attention.set_tracking_enabled(enabled)
        return {"status": "following" if enabled else "stopped following"}
