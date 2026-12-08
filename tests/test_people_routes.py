from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_home.people.client import IdentityError
from reachy_home.people_routes import register_people_methods


def _methods(people: MagicMock) -> dict[str, Any]:
    rpc = MagicMock()
    register_people_methods(rpc, people)
    return {call.args[0]: call.args[1] for call in rpc.register.call_args_list}


@pytest.mark.asyncio
async def test_add_voice_sample_defaults_to_eight_seconds_and_reports_failures_readably() -> None:
    """The page sends only a name; a service failure comes back as an error carrying its message."""
    people = MagicMock(add_voice_sample=AsyncMock(return_value={"name": "Alex", "samples": 1, "consistency": None}))
    methods = _methods(people)

    assert (await methods["people.add_voice_sample"]({"name": " Alex "}))["samples"] == 1
    people.add_voice_sample.assert_awaited_once_with("Alex", 8.0)

    people.add_voice_sample.side_effect = IdentityError("need at least 1 s of audio")
    with pytest.raises(JsonRpcError, match="need at least 1 s"):
        await methods["people.add_voice_sample"]({"name": "Alex"})


@pytest.mark.asyncio
async def test_a_missing_name_or_bad_seconds_is_invalid_params() -> None:
    """Nothing is recorded for a request that cannot work."""
    people = MagicMock(add_voice_sample=AsyncMock(), delete=AsyncMock())
    methods = _methods(people)

    for method, params in [
        ("people.add_voice_sample", {}),
        ("people.add_voice_sample", {"name": "Alex", "seconds": "long"}),
        ("people.delete", {"name": ""}),
    ]:
        with pytest.raises(JsonRpcError):
            await methods[method](params)

    people.add_voice_sample.assert_not_awaited()
    people.delete.assert_not_awaited()


def test_speaker_changes_are_pushed_as_notifications() -> None:
    """The People page hears who speaks without polling."""
    rpc = MagicMock()
    people = MagicMock()
    register_people_methods(rpc, people)

    people.on_speaker({"name": "Alex", "score": 0.8})

    rpc.broadcast_threadsafe.assert_called_once_with("people.speaker", {"name": "Alex", "score": 0.8})
