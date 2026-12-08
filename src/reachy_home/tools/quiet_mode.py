import logging
from typing import Any

from reachy_home.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class QuietModeTool(Tool):
    """Go quiet until someone says "Reachy, disable quiet mode"."""

    name = "quiet_mode"
    description = (
        "Go quiet: after this, nothing you say is heard and you do nothing until someone says "
        '"Reachy, disable quiet mode". Call it when asked to be quiet, stop talking, or go into quiet mode. '
        "Say a very short goodbye-for-now in the same reply, before calling it."
    )
    needs_response = False
    parameters_schema = {"type": "object", "properties": {}, "required": []}

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Turn quiet mode on."""
        logger.info("Tool call: quiet_mode")
        if deps.quiet is None:
            return {"error": "quiet mode is unavailable"}
        deps.quiet.set(True, "asked in conversation")
        return {"status": "quiet until someone says 'Reachy, disable quiet mode'"}
