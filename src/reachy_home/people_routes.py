"""JSON-RPC methods for the people the robot knows by voice and face, and the people.speaker notification."""

import logging
from typing import Any

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_home.people.client import IdentityError
from reachy_home.people.service import DEFAULT_ENROL_SECONDS, People


logger = logging.getLogger(__name__)


def register_people_methods(rpc: JsonRpcServer, people: People) -> None:
    """Register people.list, add_voice_sample, add_face_sample and delete, and push people.speaker on every change."""

    def _name(params: dict[str, Any]) -> str:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            raise JsonRpcError("name must be a non-empty string", reason="invalid_params", code=-32602)
        return name.strip()

    def _unavailable(error: IdentityError) -> JsonRpcError:
        logger.warning("People request failed: %s", error)
        return JsonRpcError(str(error), reason="identity_unavailable")

    async def _list(_params: dict[str, Any]) -> dict[str, Any]:
        return await people.list_people()

    async def _add_voice_sample(params: dict[str, Any]) -> dict[str, Any]:
        seconds = params.get("seconds", DEFAULT_ENROL_SECONDS)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise JsonRpcError("seconds must be a number", reason="invalid_params", code=-32602)
        try:
            return await people.add_voice_sample(_name(params), float(seconds))
        except IdentityError as e:
            raise _unavailable(e) from e

    async def _add_face_sample(params: dict[str, Any]) -> dict[str, Any]:
        try:
            return await people.add_face_sample(_name(params))
        except IdentityError as e:
            raise _unavailable(e) from e

    async def _delete(params: dict[str, Any]) -> dict[str, str]:
        try:
            return await people.delete(_name(params))
        except IdentityError as e:
            raise _unavailable(e) from e

    rpc.register("people.list", _list)
    rpc.register("people.add_voice_sample", _add_voice_sample)
    rpc.register("people.add_face_sample", _add_face_sample)
    rpc.register("people.delete", _delete)
    people.on_speaker = lambda speaker: rpc.broadcast_threadsafe("people.speaker", speaker)
