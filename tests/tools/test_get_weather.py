from typing import Any
from unittest.mock import MagicMock
from collections.abc import Callable

import httpx
import pytest

from reachy_home.tools.core_tools import ToolDependencies
from reachy_home.tools.get_weather import GetWeather


_HTTP_CLIENT = httpx.AsyncClient
FORECAST = {
    "current": {"temperature_2m": 38.6, "apparent_temperature": 32.4, "weather_code": 3, "wind_speed_10m": 7.8},
    "daily": {
        "time": ["2026-12-08", "2026-12-09", "2026-12-10"],
        "weather_code": [3, 71, 0],
        "temperature_2m_max": [44.6, 35.2, 40.0],
        "temperature_2m_min": [30.1, 25.5, 28.0],
        "precipitation_probability_max": [10, 80, None],
    },
}
PORTLANDS = [
    {"name": "Portland", "admin1": "Oregon", "country": "United States", "latitude": 45.5, "longitude": -122.7},
    {"name": "Portland", "admin1": "Maine", "country": "United States", "latitude": 43.7, "longitude": -70.3},
]


def _deps() -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


def _network(
    monkeypatch: pytest.MonkeyPatch, respond: Callable[[httpx.Request], httpx.Response]
) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return respond(request)

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: _HTTP_CLIENT(transport=httpx.MockTransport(handle), **kwargs)
    )
    return requests


def _services(request: httpx.Request) -> httpx.Response:
    body: dict[str, Any]
    if request.url.host == "ipwho.is":
        body = {"success": True, "city": "Boulder", "region": "Colorado", "latitude": 40.0, "longitude": -105.3}
    elif request.url.host.startswith("geocoding"):
        body = {"results": PORTLANDS} if request.url.params["name"] == "Portland" else {}
    else:
        body = FORECAST
    return httpx.Response(200, json=body)


@pytest.mark.asyncio
async def test_home_weather_is_spoken_in_fahrenheit_words_and_home_is_found_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No location means here, never a question; temperatures come out as 'degrees', which the voice reads right."""
    requests = _network(monkeypatch, _services)
    tool = GetWeather()

    result = await tool(_deps())
    await tool(_deps(), location="")

    assert result["place"] == "Boulder, Colorado"
    assert result["summary"] == (
        "In Boulder, Colorado it is 39 degrees Fahrenheit and overcast, feeling like 32, with wind at 8 miles per "
        "hour. Today: overcast, high 45, low 30 degrees, 10 percent chance of rain or snow. Tomorrow: light snow, "
        "high 35, low 26 degrees, 80 percent chance of rain or snow. Thursday: clear, high 40, low 28 degrees."
    )
    forecast = requests[1].url.params
    assert (forecast["latitude"], forecast["temperature_unit"], forecast["wind_speed_unit"]) == (
        "40.0",
        "fahrenheit",
        "mph",
    )
    assert [r.url.host for r in requests].count("ipwho.is") == 1


@pytest.mark.asyncio
async def test_a_named_place_uses_its_region_to_pick_among_namesakes(monkeypatch: pytest.MonkeyPatch) -> None:
    """'Portland, Maine' is the Maine one, not the first Portland found; an unknown place is a plain error."""
    requests = _network(monkeypatch, _services)

    result = await GetWeather()(_deps(), location="Portland, Maine")

    assert result["place"] == "Portland, Maine"
    assert requests[-1].url.params["latitude"] == "43.7"
    assert "error" in await GetWeather()(_deps(), location="Nowhereville")


@pytest.mark.asyncio
async def test_an_unreachable_weather_service_is_an_error_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model hears the service is down rather than the tool raising into the conversation."""

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    _network(monkeypatch, offline)

    assert await GetWeather()(_deps(), location="Portland") == {
        "error": "the weather service is unreachable right now"
    }
