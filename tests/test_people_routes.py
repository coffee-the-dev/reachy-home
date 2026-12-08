import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_home.people.client import IdentityError
from reachy_home.people_routes import register_people_methods
from reachy_home.people.service import Heard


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


@pytest.mark.asyncio
async def test_heard_utterances_are_listed_fetched_and_enrolled_by_id() -> None:
    """Clips are listed without audio, fetched one at a time, and enrolled by id; a dropped id is an error."""
    clip = Heard(7, 1000.0, None, 0.21, b"RIFF....WAVE")
    people = MagicMock(heard=MagicMock(return_value=[clip]), add_heard_voice=AsyncMock(return_value={"samples": 1}))
    methods = _methods(people)

    assert await methods["people.heard"]({}) == {"heard": [{"id": 7, "at": 1000.0, "name": None, "score": 0.21}]}
    audio = await methods["people.heard_audio"]({"id": 7})
    assert base64.b64decode(audio["wav_base64"]) == b"RIFF....WAVE"
    assert await methods["people.add_heard_voice"]({"name": "Maya", "id": 7}) == {"samples": 1}
    people.add_heard_voice.assert_awaited_once_with("Maya", b"RIFF....WAVE")

    with pytest.raises(JsonRpcError, match="no utterance 8"):
        await methods["people.add_heard_voice"]({"name": "Maya", "id": 8})


def test_speaker_changes_are_pushed_as_notifications() -> None:
    """The People page hears who speaks without polling."""
    rpc = MagicMock()
    people = MagicMock()
    register_people_methods(rpc, people)

    people.on_speaker({"name": "Alex", "score": 0.8})

    rpc.broadcast_threadsafe.assert_called_once_with("people.speaker", {"name": "Alex", "score": 0.8})
