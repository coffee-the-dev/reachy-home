"""JSON-RPC methods for the attention settings and diagnostics, and the diagnostics camera frame over HTTP."""

import logging
from typing import Any
from collections.abc import Callable

from fastapi import FastAPI, Response

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_home.attention.settings import AttentionSettings
from reachy_home.attention.controller import AttentionController


logger = logging.getLogger(__name__)


def register_attention_methods(
    rpc: JsonRpcServer,
    attention: AttentionController,
    persist: Callable[[dict[str, Any]], None],
    app: FastAPI | None = None,
) -> None:
    """Register attention.get, attention.set and attention.debug, and GET /api/attention/frame.jpg on ``app``."""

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
    rpc.register("attention.debug", lambda _params: attention.debug())

    if app is not None:

        @app.get("/api/attention/frame.jpg")
        def _frame() -> Response:
            view = attention.last_view()
            if view is None:
                return Response(status_code=204)
            return Response(view.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
