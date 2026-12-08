"""JSON-RPC methods for the attention settings: sound turning, following people and the idle scan."""

import logging
from typing import Any
from collections.abc import Callable

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_mini_conversation_app.attention.settings import AttentionSettings
from reachy_mini_conversation_app.attention.controller import AttentionController


logger = logging.getLogger(__name__)


def register_attention_methods(
    rpc: JsonRpcServer,
    attention: AttentionController,
    persist: Callable[[dict[str, Any]], None],
) -> None:
    """Register attention.get and attention.set; a change applies on the next tick and is saved."""

    def _get(_params: dict[str, Any]) -> dict[str, Any]:
        return attention.describe()

    def _set(params: dict[str, Any]) -> dict[str, Any]:
        try:
            settings = AttentionSettings.from_dict(params, base=attention.settings)
        except ValueError as e:
            raise JsonRpcError(str(e), reason="invalid_params", code=-32602) from e
        attention.update_settings(settings)
        persist(settings.to_dict())
        logger.info("Attention settings changed over /rpc: %s", ", ".join(sorted(params)))
        return attention.describe()

    rpc.register("attention.get", _get)
    rpc.register("attention.set", _set)
