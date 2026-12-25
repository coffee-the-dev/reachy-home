"""Async client for the speaker-id, faces and transcription HTTP APIs that identify people and hear them."""

from typing import Any
from urllib.parse import quote

import httpx


# Short: identification runs after every utterance and must not pile up behind a dead link.
_TIMEOUT = httpx.Timeout(10.0, connect=3.0)
# The speech recogniser behind the same base URL; the conversation's gateway uses it too.
TRANSCRIPTION_MODEL = "Qwen/Qwen3-ASR-1.7B"


class IdentityError(Exception):
    """A failed call to an identity service, with a message fit to show the user."""

    def __init__(self, message: str, status: int | None = None) -> None:
        """Keep the HTTP ``status`` when the service answered."""
        super().__init__(message)
        self.status = status


class IdentityClient:
    """Talk to the speaker-id, faces and transcription services behind one base URL.

    A client per request: calls come from the conversation loop and the RPC loop, and a connection pool belongs to one.
    """

    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        """Use the services at ``base_url`` (empty: none); ``transport`` replaces the network in tests."""
        self._base_url = base_url.rstrip("/")
        self._transport = transport

    @property
    def configured(self) -> bool:
        """Whether there is a service to call."""
        return bool(self._base_url)

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        if not self.configured:
            raise IdentityError("not configured: set IDENTITY_URL")
        try:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=_TIMEOUT, transport=self._transport) as http:
                response = await http.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise IdentityError(f"identity service unreachable ({type(e).__name__}: {e})") from e
        if response.is_success:
            return response.json()
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = response.reason_phrase
        raise IdentityError(str(detail), response.status_code)

    async def speakers(self) -> list[dict[str, Any]]:
        """Return the enrolled voices: name, samples, updated."""
        return list((await self._request("GET", "/v1/speakers"))["speakers"])

    async def faces(self) -> list[dict[str, Any]]:
        """Return the enrolled faces: name, samples, updated."""
        return list((await self._request("GET", "/v1/faces"))["faces"])

    async def identify_voice(self, wav: bytes) -> dict[str, Any]:
        """Return the best-matching speaker (or None) for one utterance as WAV."""
        files = {"file": ("utterance.wav", wav, "audio/wav")}
        return dict(await self._request("POST", "/v1/speakers/identify", files=files))

    async def transcribe(self, wav: bytes) -> str:
        """Return what was said in one utterance as WAV."""
        files = {"file": ("utterance.wav", wav, "audio/wav")}
        data = {"model": TRANSCRIPTION_MODEL}
        return str((await self._request("POST", "/v1/audio/transcriptions", files=files, data=data))["text"])

    async def add_voice_sample(self, name: str, wav: bytes) -> dict[str, Any]:
        """Add a WAV sample to ``name``'s voice."""
        files = {"file": ("sample.wav", wav, "audio/wav")}
        return dict(await self._request("POST", f"/v1/speakers/{quote(name, safe='')}/samples", files=files))

    async def add_face_sample(self, name: str, image: bytes) -> dict[str, Any]:
        """Add the largest face in a JPEG to ``name``'s face."""
        files = {"file": ("frame.jpg", image, "image/jpeg")}
        return dict(await self._request("POST", f"/v1/faces/{quote(name, safe='')}/samples", files=files))

    async def delete_voice(self, name: str) -> None:
        """Delete ``name``'s voice; one that was never enrolled is fine."""
        await self._delete(f"/v1/speakers/{quote(name, safe='')}")

    async def delete_face(self, name: str) -> None:
        """Delete ``name``'s face; one that was never enrolled is fine."""
        await self._delete(f"/v1/faces/{quote(name, safe='')}")

    async def _delete(self, path: str) -> None:
        try:
            await self._request("DELETE", path)
        except IdentityError as e:
            if e.status != 404:
                raise
