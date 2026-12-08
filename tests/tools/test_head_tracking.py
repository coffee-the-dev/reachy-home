from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.head_tracking import HeadTracking


@pytest.mark.asyncio
async def test_head_tracking_enables_and_disables() -> None:
    """The tool switches following people on and off."""
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), attention=MagicMock())

    result = await HeadTracking()(deps, enabled=True)
    deps.attention.set_tracking_enabled.assert_called_with(True)
    assert result == {"status": "following"}

    result = await HeadTracking()(deps, enabled=False)
    deps.attention.set_tracking_enabled.assert_called_with(False)
    assert result == {"status": "stopped following"}
