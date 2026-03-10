"""
aqi_weather.py
──────────────
WeatherModule — fetches current meteorological conditions for a given
lat/lon from the Open-Meteo free API (no key required).

Returns a dict with keys: temp, humidity, wind_speed, wind_direction.
Implements retry + exponential back-off for rate-limit / transient errors.
"""

from __future__ import annotations
import time
import logging
from datetime import datetime
from typing import Optional

import requests

from aqi_config import (
    OPEN_METEO_URL,
    OPEN_METEO_PARAMS,
    API_TIMEOUT,
    API_MAX_RETRIES,
)

logger = logging.getLogger(__name__)


class WeatherModule:
    """
    Real-time weather fetcher backed by Open-Meteo.

    Usage
    ─────
    wm = WeatherModule()
    data = wm.get_current_weather(28.6139, 77.2090)
    # {'temp': 32.1, 'humidity': 55.0, 'wind_speed': 12.3, 'wind_direction': 270.0}
    """

    def __init__(
        self,
        timeout:     int = API_TIMEOUT,
        max_retries: int = API_MAX_RETRIES,
    ) -> None:
        self.timeout     = timeout
        self.max_retries = max_retries
        self._session    = requests.Session()

    # ── Public API ───────────────────────────────────────────────────────────

    def get_current_weather(
        self, lat: float, lon: float
    ) -> Optional[dict]:
        """
        Fetch current weather for (lat, lon).

        Returns
        ───────
        dict  with keys: temp, humidity, wind_speed, wind_direction
              All values are floats. Returns None on complete failure.
        """
        # Pass lists as-is so requests encodes them as repeated keys
        # (current=temperature_2m&current=relative_humidity_2m&…)
        # rather than joining with commas, which requests would URL-encode
        # as %2C and Open-Meteo would not recognise.
        params = {
            "latitude":  lat,
            "longitude": lon,
            **OPEN_METEO_PARAMS,
        }

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._session.get(
                    OPEN_METEO_URL,
                    params=params,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                result = self._parse_response(data)
                logger.info(
                    "Weather [Open-Meteo] (%.4f, %.4f): %s",
                    lat, lon, result,
                )
                return result

            except requests.exceptions.HTTPError as exc:
                status = exc.response.status_code if exc.response else 0
                if status == 429:
                    wait = 60 * attempt
                    logger.warning(
                        "Open-Meteo rate-limit (attempt %d/%d). "
                        "Sleeping %ds …", attempt, self.max_retries, wait,
                    )
                    time.sleep(wait)
                else:
                    logger.error("Open-Meteo HTTP error: %s", exc)
                    break

            except requests.exceptions.Timeout:
                wait = 5 * attempt
                logger.warning(
                    "Open-Meteo timeout (attempt %d/%d). Retrying in %ds …",
                    attempt, self.max_retries, wait,
                )
                time.sleep(wait)

            except requests.exceptions.RequestException as exc:
                logger.error("Open-Meteo request failed: %s", exc)
                break

        logger.warning(
            "Weather fetch failed for (%.4f, %.4f) after %d attempts.",
            lat, lon, self.max_retries,
        )
        return None

    # ── Internal helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _parse_response(data: dict) -> dict:
        """Extract current-weather values from Open-Meteo JSON payload."""
        current = data.get("current", {})
        units   = data.get("current_units", {})

        def _safe(key: str) -> Optional[float]:
            val = current.get(key)
            return float(val) if val is not None else None

        result = {
            "temp":           _safe("temperature_2m"),
            "humidity":       _safe("relative_humidity_2m"),
            "wind_speed":     _safe("wind_speed_10m"),
            "wind_direction": _safe("wind_direction_10m"),
            "units": {
                "temp":           units.get("temperature_2m", "°C"),
                "humidity":       units.get("relative_humidity_2m", "%"),
                "wind_speed":     units.get("wind_speed_10m", "km/h"),
                "wind_direction": units.get("wind_direction_10m", "°"),
            },
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        return result

    def get_weather_for_batch(
        self, locations: list[tuple[float, float]]
    ) -> list[Optional[dict]]:
        """Convenience wrapper to fetch weather for multiple coordinates."""
        results = []
        for lat, lon in locations:
            results.append(self.get_current_weather(lat, lon))
            time.sleep(0.3)  # polite pause between requests
        return results
