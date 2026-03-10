"""
aqi_cpcb.py
───────────
CPCBModule — attempts to fetch real-time AQI from the
World Air Quality Index (WAQI) API, which aggregates official
CPCB station telemetry across India.

Failure modes handled
─────────────────────
• Missing / 'demo' token         → returns None (triggers synthetic fallback)
• HTTP 429 / minutely rate-limit → sleeps and retries up to max_retries
• Connection timeout             → retries with exponential back-off
• Station not found / no data    → returns None

A WAQI API token is FREE at https://aqicn.org/api/
Set the environment variable WAQI_TOKEN or pass it to the constructor.
"""

from __future__ import annotations
import time
import logging
from typing import Optional

import requests

from aqi_config import (
    WAQI_TOKEN,
    WAQI_GEO_URL,
    API_TIMEOUT,
    API_MAX_RETRIES,
    AQI_CAP,
)

logger = logging.getLogger(__name__)


class CPCBModule:
    """
    Real-time AQI fetcher that proxies CPCB/WAQI station data.

    Usage
    ─────
    cpcb = CPCBModule()
    aqi  = cpcb.get_realtime_aqi(28.6139, 77.2090)
    # Returns float AQI value, or None if no station data is available.
    """

    def __init__(
        self,
        token:       str = WAQI_TOKEN,
        timeout:     int = API_TIMEOUT,
        max_retries: int = API_MAX_RETRIES,
    ) -> None:
        self.token       = token
        self.timeout     = timeout
        self.max_retries = max_retries
        self._session    = requests.Session()
        self._session.headers.update({"Accept": "application/json"})

        if self.token in ("demo", "", None):
            logger.warning(
                "WAQI_TOKEN is not set. "
                "Real-time data will be limited. "
                "Get a free key at https://aqicn.org/api/"
            )

    # ── Public API ───────────────────────────────────────────────────────────

    def get_realtime_aqi(
        self, lat: float, lon: float
    ) -> Optional[float]:
        """
        Query the nearest monitoring station for (lat, lon).

        Returns
        ───────
        float  : AQI from the nearest official station  (capped at AQI_CAP)
        None   : if no data is available (triggers synthetic fallback)
        """
        url = WAQI_GEO_URL.format(lat=lat, lon=lon, token=self.token)

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._session.get(url, timeout=self.timeout)
                resp.raise_for_status()
                payload = resp.json()
                return self._parse_waqi(payload, lat, lon)

            except requests.exceptions.HTTPError as exc:
                status = exc.response.status_code if exc.response else 0
                if status == 429:
                    wait = 65 * attempt   # minutely limit — wait >1 min
                    logger.warning(
                        "WAQI rate-limit hit (attempt %d/%d). "
                        "Sleeping %ds …", attempt, self.max_retries, wait,
                    )
                    time.sleep(wait)
                else:
                    logger.warning("WAQI HTTP %d: %s", status, exc)
                    return None

            except requests.exceptions.Timeout:
                wait = 3 ** attempt       # 3 s, 9 s, 27 s …
                logger.warning(
                    "WAQI timeout (attempt %d/%d). Retrying in %ds …",
                    attempt, self.max_retries, wait,
                )
                time.sleep(wait)

            except requests.exceptions.RequestException as exc:
                logger.warning("WAQI request exception: %s", exc)
                return None

        logger.info(
            "CPCB/WAQI: no data for (%.4f, %.4f) → synthetic fallback.",
            lat, lon,
        )
        return None

    def get_station_details(
        self, lat: float, lon: float
    ) -> Optional[dict]:
        """
        Return extended station metadata (station name, dominant pollutant,
        individual pollutant readings) if available.
        """
        url = WAQI_GEO_URL.format(lat=lat, lon=lon, token=self.token)
        try:
            resp = self._session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") != "ok":
                return None
            data = payload["data"]
            iaqi = data.get("iaqi", {})
            station_geo = data.get("city", {}).get("geo") or []
            return {
                "station":            data.get("city", {}).get("name", "Unknown"),
                "station_lat":        station_geo[0] if len(station_geo) >= 2 else None,
                "station_lon":        station_geo[1] if len(station_geo) >= 2 else None,
                "aqi":                self._safe_aqi(data.get("aqi")),
                "dominant_pollutant": data.get("dominentpol", "N/A"),
                "pm25":               iaqi.get("pm25", {}).get("v"),
                "pm10":               iaqi.get("pm10", {}).get("v"),
                "no2":                iaqi.get("no2",  {}).get("v"),
                "co":                 iaqi.get("co",   {}).get("v"),
                "so2":                iaqi.get("so2",  {}).get("v"),
                "o3":                 iaqi.get("o3",   {}).get("v"),
                "time":               data.get("time", {}).get("s", "N/A"),
            }
        except Exception as exc:
            logger.warning("Could not fetch station details: %s", exc)
            return None

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _parse_waqi(
        self, payload: dict, lat: float, lon: float
    ) -> Optional[float]:
        status = payload.get("status")
        if status == "error":
            msg = payload.get("data", "unknown error")
            logger.info("WAQI status=error for (%.4f, %.4f): %s", lat, lon, msg)
            return None
        if status != "ok":
            return None

        aqi_val = payload.get("data", {}).get("aqi")
        return self._safe_aqi(aqi_val)

    @staticmethod
    def _safe_aqi(value) -> Optional[float]:
        """Convert WAQI aqi field to float, return None if non-numeric."""
        try:
            v = float(value)
            return min(v, AQI_CAP)
        except (TypeError, ValueError):
            return None
