"""JSON-RPC methods and HTTP upload route for wake word settings, status, and custom ONNX models."""

import asyncio
import logging
from typing import Any
from collections.abc import Callable, Awaitable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_home.wake_word.settings import WakeWordSettings
from reachy_home.wake_word.controller import WakeWordController


logger = logging.getLogger(__name__)


def register_wake_word_methods(
    rpc: JsonRpcServer,
    wake_word: WakeWordController,
    persist: Callable[[dict[str, Any]], None],
    *,
    interrupt: Callable[[], Awaitable[None]] | None = None,
    app: FastAPI | None = None,
) -> None:
    """Register ``wake.*`` JSON-RPC methods, ``wake.changed`` pushes, and ``POST /api/wake-word/models``."""

    def _get(_params: dict[str, Any]) -> dict[str, Any]:
        return wake_word.describe()

    async def _set(params: dict[str, Any]) -> dict[str, Any]:
        try:
            updated = WakeWordSettings.from_dict(params, base=wake_word.settings)
        except ValueError as exc:
            raise JsonRpcError(str(exc), reason="invalid_params", code=-32602) from exc
        try:
            snapshot = await asyncio.to_thread(wake_word.update_settings, updated)
        except (FileNotFoundError, ValueError) as exc:
            raise JsonRpcError(str(exc), reason="invalid_params", code=-32602) from exc
        except Exception as exc:
            logger.warning("Failed to load wake word detector: %s", exc)
            raise JsonRpcError(
                f"Could not load wake word model: {exc}", reason="wake_load_failed", code=-32000
            ) from exc
        persist(updated.to_dict())
        logger.info("Wake word settings changed over /rpc: %s", ", ".join(sorted(params)))
        return snapshot

    def _wake(_params: dict[str, Any]) -> dict[str, Any]:
        return wake_word.wake("the page")

    async def _standby(_params: dict[str, Any]) -> dict[str, Any]:
        snapshot = wake_word.standby("the page")
        if interrupt is not None:
            await interrupt()
        return snapshot

    def _delete_model(params: dict[str, Any]) -> dict[str, Any]:
        model_id = params.get("model")
        if not isinstance(model_id, str) or not model_id.strip():
            raise JsonRpcError("model must be a non-empty string", reason="invalid_params", code=-32602)
        try:
            wake_word.delete_model(model_id.strip())
        except (FileNotFoundError, ValueError) as exc:
            raise JsonRpcError(str(exc), reason="invalid_params", code=-32602) from exc
        return wake_word.describe()

    rpc.register("wake.get", _get)
    rpc.register("wake.set", _set)
    rpc.register("wake.wake", _wake)
    rpc.register("wake.standby", _standby)
    rpc.register("wake.delete_model", _delete_model)
    wake_word.listen(lambda snapshot: rpc.broadcast_threadsafe("wake.changed", snapshot))

    if app is not None:

        @app.post("/api/wake-word/models")
        async def _upload_model(request: Request, filename: str = "") -> JSONResponse:
            target_name = filename.strip() or (request.headers.get("x-filename") or "").strip()
            if not target_name:
                return JSONResponse({"detail": "Missing filename query parameter"}, status_code=400)
            payload = await request.body()
            try:
                info = await asyncio.to_thread(wake_word.upload_model, target_name, payload)
            except ValueError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=400)
            return JSONResponse({"model": info.to_dict(), "wake": wake_word.describe()}, status_code=201)
