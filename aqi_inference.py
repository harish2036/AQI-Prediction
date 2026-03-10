"""
aqi_inference.py
────────────────
AQIInferenceEngine — the master prediction facade.

Decision tree for predict_aqi(location_name)
─────────────────────────────────────────────
1. Geocode location_name → (lat, lon)
2. Try CPCB/WAQI station  → real AQI value
   ✓ found  : return {"source": "CPCB", "aqi": …}
   ✗ missing: fall through to synthetic
3. Fetch current weather   via Open-Meteo
4. Build feature vector    [lat, lon, weather, time-features, NaN for PM2.5/PM10]
5. XGBoost inference       → Synthetic AQI Estimate
   return {"source": "Synthetic", "aqi": …}

Model loading
─────────────
The XGBoost model is loaded once (lazy-singleton) and reused for all calls.
If aqi_model.json doesn't exist, the engine raises a clear RuntimeError.
"""

from __future__ import annotations
import os
import logging
import re
from datetime import datetime
from typing import Optional
import math

import numpy as np
import pandas as pd
import xgboost as xgb

from aqi_config import (
    MODEL_PATH,
    FEATURE_COLS,
    AQI_CAP,
    get_aqi_category,
)
from aqi_geocoder import GeocoderModule
from aqi_weather  import WeatherModule
from aqi_cpcb     import CPCBModule

logger = logging.getLogger(__name__)

MAX_STATION_DISTANCE_KM = 150.0


class AQIInferenceEngine:
    """
    Master prediction class for the Spatiotemporal AQI system.

    Usage
    ─────
    engine = AQIInferenceEngine()
    result = engine.predict_aqi("Delhi")
    result = engine.predict_aqi("Mysore")
    result = engine.predict_aqi_by_coords(12.97, 77.59)
    """

    def __init__(
        self,
        model_path:   str = MODEL_PATH,
        waqi_token:   Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self._model:    Optional[xgb.XGBRegressor] = None
        self._geocoder  = GeocoderModule()
        self._weather   = WeatherModule()
        self._cpcb      = CPCBModule(
            token=waqi_token or os.getenv("WAQI_TOKEN", "5db7cad8e3e9dac7e0a1aadc8b4e860bb406f55b")
        )

    # ── Lazy model loader ─────────────────────────────────────────────────────

    @property
    def model(self) -> xgb.XGBRegressor:
        if self._model is None:
            if not os.path.exists(self.model_path):
                raise RuntimeError(
                    f"Model not found at '{self.model_path}'. "
                    "Run train_model.py first."
                )
            logger.info("Loading XGBoost model from %s …", self.model_path)
            m = xgb.XGBRegressor()
            m.load_model(self.model_path)
            m.set_params(device="cpu")
            m.get_booster().set_param({"device": "cpu"})
            self._model = m
            logger.info("Model loaded.")
        return self._model

    # ── Public API ────────────────────────────────────────────────────────────

    def predict_aqi(self, location_name: str) -> dict:
        """
        Full inference pipeline for a named location.

        Returns
        ───────
        {
          "location":    "Delhi",
          "latitude":    28.6139,
          "longitude":   77.2090,
          "aqi":         187.3,
          "label":       "Moderate",
          "colour":      "#ffff00",
          "range":       "101–200",
          "source":      "CPCB" | "Synthetic",
          "station":     "Delhi US Embassy"  (if CPCB)  | None,
          "weather":     {temp, humidity, wind_speed, wind_direction},
          "timestamp":   "2025-07-01 14:32:00",
        }
        """
        # ── 1. Geocode ────────────────────────────────────────────────────────
        try:
            lat, lon = self._geocoder.get_coordinates(location_name)
        except ValueError as exc:
            return self._error_response(str(exc), location_name)

        return self._run_pipeline(
            lat=lat, lon=lon, location_name=location_name
        )

    def predict_aqi_by_coords(
        self, lat: float, lon: float, label: str = ""
    ) -> dict:
        """Same as predict_aqi but accepts raw coordinates directly."""
        location_name = label or f"({lat:.4f}, {lon:.4f})"
        return self._run_pipeline(lat=lat, lon=lon, location_name=location_name)

    # ── Internal pipeline ─────────────────────────────────────────────────────

    def _run_pipeline(
        self, lat: float, lon: float, location_name: str
    ) -> dict:
        now = datetime.now()
        base = {
            "location":  location_name,
            "latitude":  lat,
            "longitude": lon,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "weather":   None,
            "station":   None,
        }

        # ── 2. Try CPCB/WAQI live sensor ─────────────────────────────────────
        logger.info("Step 2: Querying CPCB/WAQI for (%.4f, %.4f) …", lat, lon)
        station_info = self._cpcb.get_station_details(lat, lon)
        live_aqi = station_info.get("aqi") if station_info else self._cpcb.get_realtime_aqi(lat, lon)
        if live_aqi is not None and self._is_valid_live_result(
            requested_location=location_name,
            requested_lat=lat,
            requested_lon=lon,
            station_info=station_info,
        ):
            cat = get_aqi_category(live_aqi)
            return {
                **base,
                **cat,
                "source":  "CPCB",
                "station": station_info.get("station") if station_info else None,
                "weather": self._weather.get_current_weather(lat, lon),
            }

        # ── 3. Fetch current weather ──────────────────────────────────────────
        logger.info(
            "Step 3: CPCB unavailable — fetching weather for synthetic inference …"
        )
        weather = self._weather.get_current_weather(lat, lon)
        base["weather"] = weather

        # ── 4 & 5. Build feature vector → XGBoost predict ───────────────────
        logger.info("Step 4/5: Running XGBoost synthetic inference …")
        aqi_val = self._synthetic_predict(lat, lon, weather, now)
        if aqi_val is None:
            return self._error_response(
                "Weather data unavailable and no model prediction possible.",
                location_name, lat=lat, lon=lon,
            )

        cat = get_aqi_category(aqi_val)
        return {
            **base,
            **cat,
            "source":  "Synthetic",
            "station": None,
        }

    def _synthetic_predict(
        self,
        lat:     float,
        lon:     float,
        weather: Optional[dict],
        now:     datetime,
    ) -> Optional[float]:
        """Build a feature row and run the XGBoost model."""
        row = {
            "Latitude":      lat,
            "Longitude":     lon,
            "Month":         now.month,
            "Day_of_Year":   now.timetuple().tm_yday,
            "Year":          now.year,
            # PM2.5, PM10 intentionally NaN — XGBoost sparsity-aware handling
            "PM2.5":         np.nan,
            "PM10":          np.nan,
        }

        if weather:
            row["temp"]           = weather.get("temp")
            row["humidity"]       = weather.get("humidity")
            row["wind_speed"]     = weather.get("wind_speed")
            row["wind_direction"] = weather.get("wind_direction")
        else:
            row.update({"temp": np.nan, "humidity": np.nan,
                        "wind_speed": np.nan, "wind_direction": np.nan})

        # Align with exact feature columns the model was trained on
        X = pd.DataFrame([row])
        # Keep only columns the model knows; add missing ones as NaN
        model_features = self.model.feature_names_in_ \
            if hasattr(self.model, "feature_names_in_") else FEATURE_COLS
        for col in model_features:
            if col not in X.columns:
                X[col] = np.nan
        X = X[model_features]

        raw = self.model.predict(X)[0]
        return float(np.clip(raw, 0, AQI_CAP))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _is_valid_live_result(
        self,
        requested_location: str,
        requested_lat: float,
        requested_lon: float,
        station_info: Optional[dict],
    ) -> bool:
        """
        Accept live data only when the returned station plausibly matches the
        requested place. This avoids demo-token responses from unrelated cities.
        """
        if not station_info:
            logger.info("WAQI validation failed: missing station metadata.")
            return False

        station_name = station_info.get("station") or ""
        station_lat = station_info.get("station_lat")
        station_lon = station_info.get("station_lon")

        if station_lat is not None and station_lon is not None:
            distance_km = self._haversine_km(
                requested_lat, requested_lon, float(station_lat), float(station_lon)
            )
            if distance_km > MAX_STATION_DISTANCE_KM:
                logger.warning(
                    "Rejecting WAQI station '%s': %.1f km from requested location '%s'.",
                    station_name or "Unknown",
                    distance_km,
                    requested_location,
                )
                return False

        if self._looks_like_coordinate_label(requested_location):
            return True

        if station_name and not self._station_name_matches_location(
            requested_location, station_name
        ):
            logger.warning(
                "Rejecting WAQI station '%s' for requested location '%s'.",
                station_name,
                requested_location,
            )
            return False

        return True

    @staticmethod
    def _normalize_location_tokens(value: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9]+", value.lower())
        return {tok for tok in tokens if len(tok) >= 3}

    def _station_name_matches_location(
        self, requested_location: str, station_name: str
    ) -> bool:
        requested_tokens = self._normalize_location_tokens(requested_location)
        station_tokens = self._normalize_location_tokens(station_name)
        if not requested_tokens or not station_tokens:
            return True
        return bool(requested_tokens & station_tokens)

    @staticmethod
    def _looks_like_coordinate_label(location_name: str) -> bool:
        return location_name.startswith("(") and "," in location_name

    @staticmethod
    def _haversine_km(
        lat1: float, lon1: float, lat2: float, lon2: float
    ) -> float:
        r = 6371.0
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)
        a = (
            math.sin(delta_phi / 2) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
        )
        return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    @staticmethod
    def _error_response(
        message: str,
        location: str,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
    ) -> dict:
        logger.error("Inference error for '%s': %s", location, message)
        return {
            "location":  location,
            "latitude":  lat,
            "longitude": lon,
            "aqi":       None,
            "label":     "Error",
            "colour":    "#888888",
            "range":     "N/A",
            "source":    "Error",
            "station":   None,
            "weather":   None,
            "error":     message,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
