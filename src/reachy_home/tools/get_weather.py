import asyncio
import logging
from typing import Any
from datetime import date

import httpx

from reachy_home.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

_IP_LOCATION_URL = "https://ipwho.is/?fields=success,city,region,latitude,longitude"
_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_TIMEOUT_S = 5.0
_DAY_NAMES = ("Today", "Tomorrow")
# WMO weather interpretation codes, as Open-Meteo reports them.
_CONDITIONS = {
    0: "clear",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "foggy with frost",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "freezing drizzle",
    57: "heavy freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "rain showers",
    81: "heavy rain showers",
    82: "violent rain showers",
    85: "snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "thunderstorms with heavy hail",
}


def _conditions(code: Any) -> str:
    return _CONDITIONS.get(code, "unsettled")


def _summary(place: str, forecast: dict[str, Any]) -> str:
    """Say the weather in words a speech voice reads correctly: 'degrees', never symbols or unit letters."""
    now = forecast["current"]
    parts = [
        f"In {place} it is {round(now['temperature_2m'])} degrees Fahrenheit and {_conditions(now['weather_code'])}, "
        f"feeling like {round(now['apparent_temperature'])}, with wind at {round(now['wind_speed_10m'])} miles per hour."
    ]
    daily = forecast["daily"]
    for i, day_iso in enumerate(daily["time"]):
        day = _DAY_NAMES[i] if i < len(_DAY_NAMES) else date.fromisoformat(day_iso).strftime("%A")
        rain = daily["precipitation_probability_max"][i]
        parts.append(
            f"{day}: {_conditions(daily['weather_code'][i])}, high {round(daily['temperature_2m_max'][i])}, "
            f"low {round(daily['temperature_2m_min'][i])} degrees"
            + (f", {rain} percent chance of rain or snow." if rain is not None else ".")
        )
    return " ".join(parts)


class GetWeather(Tool):
    """Report the current weather and a three-day forecast, at home or for a named place."""

    name = "get_weather"
    description = (
        "Get the current weather and the forecast for today, tomorrow and the day after. Call this directly whenever "
        "the user asks about the weather, temperature, rain or snow. Leave location empty for here: the robot works "
        "out where home is itself, so never ask the user where they are. Answer from the summary in your own words, "
        "always saying temperatures as a number of degrees, never with symbols or unit letters."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "default": "",
                "description": "A town or city, optionally with its region or country spelled out, like "
                "'Portland, Oregon'. Empty means here.",
            },
        },
        "required": [],
    }

    def __init__(self) -> None:
        """Remember where home is once found, and look it up once at a time."""
        self._home: tuple[str, float, float] | None = None
        self._home_lock = asyncio.Lock()

    async def __call__(self, deps: ToolDependencies, **kwargs: object) -> dict[str, object]:
        """Return the place and a spoken summary of its weather."""
        location = str(kwargs.get("location") or "").strip()
        logger.info("Tool call: get_weather location=%s", location)
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_S) as client:
                where = await (self._find(client, location) if location else self._find_home(client))
                if where is None:
                    return {"error": f"no place called '{location}' found; ask the user to say it another way"}
                place, latitude, longitude = where
                response = await client.get(
                    _FORECAST_URL,
                    params={
                        "latitude": latitude,
                        "longitude": longitude,
                        "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                        "temperature_unit": "fahrenheit",
                        "wind_speed_unit": "mph",
                        "timezone": "auto",
                        "forecast_days": 3,
                    },
                )
                response.raise_for_status()
                return {"place": place, "summary": _summary(place, response.json())}
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            logger.warning("Weather lookup failed: %s", e)
            return {"error": "the weather service is unreachable right now"}

    async def _find(self, client: httpx.AsyncClient, location: str) -> tuple[str, float, float] | None:
        """Geocode 'Town, Region': the first match whose region or country names the qualifier, else the first."""
        town, _, qualifier = location.partition(",")
        response = await client.get(_GEOCODE_URL, params={"name": town.strip(), "count": 10, "language": "en"})
        response.raise_for_status()
        results = response.json().get("results") or []
        if not results:
            return None
        wanted = qualifier.strip().lower()
        fields = ("admin1", "country", "country_code")
        match = next((r for r in results if wanted and any(wanted == str(r.get(f, "")).lower() for f in fields)), None)
        best = match or results[0]
        return f"{best['name']}, {best.get('admin1') or best.get('country')}", best["latitude"], best["longitude"]

    async def _find_home(self, client: httpx.AsyncClient) -> tuple[str, float, float]:
        """Locate home once from the public IP."""
        async with self._home_lock:
            if self._home is None:
                response = await client.get(_IP_LOCATION_URL)
                response.raise_for_status()
                found = response.json()
                if not found.get("success"):
                    raise ValueError("the IP location lookup failed")
                self._home = (f"{found['city']}, {found['region']}", found["latitude"], found["longitude"])
            return self._home
