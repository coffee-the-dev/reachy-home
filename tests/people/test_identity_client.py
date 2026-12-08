from collections.abc import Callable

import httpx
import pytest

from reachy_home.people.client import IdentityError, IdentityClient


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> IdentityClient:
    return IdentityClient("http://identity/", httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_a_voice_is_identified_from_a_wav_upload() -> None:
    """The WAV goes up as the multipart file; the service's answer comes back as is."""
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"speaker": "Alex", "score": 0.81, "scores": {}, "threshold": 0.6})

    result = await _client(answer).identify_voice(b"RIFFwav")

    assert result["speaker"] == "Alex"
    assert requests[0].url.path == "/v1/speakers/identify"
    assert b"RIFFwav" in requests[0].content


@pytest.mark.asyncio
async def test_the_services_reason_is_the_error_message() -> None:
    """No face in the frame reads as that, not as an HTTP code."""
    client = _client(lambda _request: httpx.Response(422, json={"detail": "no face found"}))

    with pytest.raises(IdentityError, match="no face found") as caught:
        await client.add_face_sample("Alex B", b"jpeg")

    assert caught.value.status == 422


@pytest.mark.asyncio
async def test_names_are_escaped_in_the_path() -> None:
    """A name with a space or slash cannot change which resource is addressed."""
    paths: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.raw_path.decode())
        return httpx.Response(200, json={"name": "a/b c", "samples": 1, "consistency": None})

    await _client(answer).add_face_sample("a/b c", b"jpeg")

    assert paths == ["/v1/faces/a%2Fb%20c/samples"]


@pytest.mark.asyncio
async def test_an_unreachable_service_is_a_readable_error() -> None:
    """A dead link raises IdentityError, which callers catch, rather than an httpx exception."""

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(IdentityError, match="unreachable"):
        await _client(refuse).speakers()


@pytest.mark.asyncio
async def test_deleting_an_unknown_person_is_not_an_error() -> None:
    """Someone with a voice but no face deletes cleanly from both services; other failures still surface."""
    await _client(lambda _request: httpx.Response(404, json={"detail": "unknown"})).delete_face("Alex")

    with pytest.raises(IdentityError):
        await _client(lambda _request: httpx.Response(500, text="boom")).delete_face("Alex")
