"""
aqi_geocoder.py
───────────────
GeocoderModule — converts a user-supplied city/location name into
(latitude, longitude) via a curated local dictionary first, then
falls back to Nominatim (geopy) for any unknown location.
"""

from __future__ import annotations
import logging
from typing import Optional

from aqi_config import CITY_COORDS

logger = logging.getLogger(__name__)


class GeocoderModule:
    """
    Resolves location names → (latitude, longitude).

    Resolution order
    ────────────────
    1. Normalised local dictionary (instant, no network)
    2. geopy Nominatim geocoder  (free, requires internet)
    3. Raises ValueError if both fail
    """

    # Optional geopy import — graceful if not installed
    try:
        from geopy.geocoders import Nominatim
        from geopy.exc import GeocoderTimedOut, GeocoderServiceError
        _GEOPY_AVAILABLE = True
    except ImportError:
        _GEOPY_AVAILABLE = False

    def __init__(self, user_agent: str = "aqi_monitoring_system") -> None:
        self._nominatim = None
        if self._GEOPY_AVAILABLE:
            from geopy.geocoders import Nominatim
            self._nominatim = Nominatim(user_agent=user_agent, timeout=10)

    # ── Public API ───────────────────────────────────────────────────────────

    def get_coordinates(
        self,
        location_name: str,
        country_bias: str = "India",
    ) -> tuple[float, float]:
        """
        Return (latitude, longitude) for *location_name*.

        Parameters
        ──────────
        location_name : free-text city / district / area name
        country_bias  : appended to geopy query to improve India-specific hits

        Raises
        ──────
        ValueError  : if location cannot be resolved by any means
        """
        key = location_name.strip().lower()

        # ── 1. Local dictionary lookup ───────────────────────────────────────
        coords = CITY_COORDS.get(key)
        if coords:
            logger.info("Geocoder [local dict]: %s → %s", location_name, coords)
            return coords

        # ── 2. Fuzzy match inside local dictionary (partial substring) ───────
        for city_key, city_coords in CITY_COORDS.items():
            if key in city_key or city_key in key:
                logger.info(
                    "Geocoder [fuzzy local]: '%s' matched '%s' → %s",
                    location_name, city_key, city_coords,
                )
                return city_coords

        # ── 3. Nominatim fallback ────────────────────────────────────────────
        if self._nominatim is not None:
            return self._nominatim_lookup(location_name, country_bias)

        raise ValueError(
            f"Location '{location_name}' not found in local dictionary "
            "and geopy is not installed (pip install geopy)."
        )

    def list_known_cities(self) -> list[str]:
        """Return sorted list of all cities in the local dictionary."""
        return sorted(CITY_COORDS.keys())

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _nominatim_lookup(
        self, location_name: str, country_bias: str
    ) -> tuple[float, float]:
        from geopy.exc import GeocoderTimedOut, GeocoderServiceError

        query = f"{location_name}, {country_bias}"
        logger.info("Geocoder [Nominatim]: querying '%s' …", query)
        try:
            result = self._nominatim.geocode(query)
            if result is None:
                # retry without country bias
                result = self._nominatim.geocode(location_name)
            if result:
                coords = (result.latitude, result.longitude)
                logger.info("Geocoder [Nominatim]: → %s", coords)
                return coords
        except (GeocoderTimedOut, GeocoderServiceError) as exc:
            logger.warning("Nominatim error: %s", exc)

        raise ValueError(
            f"Could not resolve location: '{location_name}'. "
            "Check spelling or try a nearby major city."
        )
