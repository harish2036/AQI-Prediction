"""
aqi_trainer.py
──────────────
AQITrainer — loads ULTIMATE_XGBOOST_DATASET.csv, engineers temporal features,
trains a GPU-accelerated XGBoost model and persists it as aqi_model.json.

Key design choices
──────────────────
• XGBoost's native sparsity-aware split-finding handles NaN in PM2.5/PM10.
• Rows with missing PM2.5/PM10 are KEPT to maintain spatial diversity.
• Rows where AQI itself is NaN are dropped (can't supervise without a label).
• GPU (CUDA) is auto-detected; falls back to CPU transparently.
"""

import os
import json
import time
import logging
import subprocess
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import xgboost as xgb

from aqi_config import (
    DATASET_PATH, MODEL_PATH,
    FEATURE_COLS, TARGET_COL,
    AQI_CAP, TEST_SIZE, RANDOM_STATE,
    XGB_PARAMS,
)

logger = logging.getLogger(__name__)


def _detect_device() -> str:
    """Return 'cuda' if an NVIDIA GPU is visible, else 'cpu'."""
    try:
        subprocess.check_output(
            ["nvidia-smi"], stderr=subprocess.DEVNULL, timeout=5
        )
        return "cuda"
    except Exception:
        return "cpu"


class AQITrainer:
    """
    End-to-end training pipeline for the Spatiotemporal AQI model.

    Usage
    ─────
    trainer = AQITrainer()
    metrics = trainer.run()          # load → engineer → train → evaluate → save
    """

    def __init__(
        self,
        dataset_path: str = DATASET_PATH,
        model_path:   str = MODEL_PATH,
    ) -> None:
        self.dataset_path = dataset_path
        self.model_path   = model_path
        self.model: Optional[xgb.XGBRegressor] = None
        self.metrics: dict = {}

    @staticmethod
    def _set_model_prediction_device(
        model: xgb.XGBRegressor,
        device: str,
    ) -> None:
        """
        Align the booster device with the prediction input device.

        Training can still run on CUDA, but this project performs evaluation and
        app inference with pandas/NumPy data on CPU.
        """
        model.set_params(device=device)
        model.get_booster().set_param({"device": device})

    # ── 1. Data loading & feature engineering ────────────────────────────────

    def load_and_prepare(self) -> pd.DataFrame:
        """
        Loads the CSV, engineers time features from 'Date', caps AQI at 500,
        and returns the cleaned DataFrame.  NaN rows in feature columns are
        preserved — XGBoost handles them via sparsity-aware splits.
        """
        logger.info("Loading dataset from %s …", self.dataset_path)
        df = pd.read_csv(self.dataset_path, low_memory=False)
        logger.info("  Raw shape: %s", df.shape)

        # ── Date → temporal features ────────────────────────────────────────
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Month"]      = df["Date"].dt.month
        df["Day_of_Year"]= df["Date"].dt.dayofyear
        df["Year"]       = df["Date"].dt.year

        # ── Target: cap and drop nulls ───────────────────────────────────────
        df[TARGET_COL] = df[TARGET_COL].clip(upper=AQI_CAP)
        before = len(df)
        df = df.dropna(subset=[TARGET_COL])
        logger.info(
            "  Dropped %d rows with null AQI → %d rows remain.",
            before - len(df), len(df),
        )

        # ── Report missingness in feature columns ────────────────────────────
        for col in FEATURE_COLS:
            if col in df.columns:
                n_miss = df[col].isna().sum()
                if n_miss:
                    pct = 100 * n_miss / len(df)
                    logger.info(
                        "  Feature '%s': %d NaN (%.1f%%) — handled by XGBoost.",
                        col, n_miss, pct,
                    )

        logger.info("  Final prepared shape: %s", df.shape)
        return df

    # ── 2. Train/test split ───────────────────────────────────────────────────

    def _split(self, df: pd.DataFrame):
        available = [c for c in FEATURE_COLS if c in df.columns]
        missing   = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            logger.warning("  Columns not found in dataset (will be skipped): %s", missing)

        X = df[available]
        y = df[TARGET_COL]
        return train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        ), available

    # ── 3. Model training ────────────────────────────────────────────────────

    def train(self, df: Optional[pd.DataFrame] = None) -> "AQITrainer":
        """Trains the XGBoost model, auto-selecting GPU/CPU."""
        if df is None:
            df = self.load_and_prepare()

        (X_train, X_test, y_train, y_test), used_cols = self._split(df)
        self._used_cols = used_cols
        self._X_test    = X_test
        self._y_test    = y_test

        device = _detect_device()
        logger.info("  Training device: %s", device.upper())

        params = dict(XGB_PARAMS)
        params["tree_method"] = "hist"
        params["device"]      = device

        self.model = xgb.XGBRegressor(**params)

        t0 = time.time()
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=100,
        )
        elapsed = time.time() - t0
        logger.info("  Training completed in %.1f s.", elapsed)
        self._set_model_prediction_device(self.model, "cpu")
        logger.info("  Prediction device reset to CPU for pandas/NumPy inference.")
        return self

    # ── 4. Evaluation ────────────────────────────────────────────────────────

    def evaluate(self) -> dict:
        """Computes R², MAE, and RMSE on the held-out test set."""
        if self.model is None:
            raise RuntimeError("Call .train() before .evaluate().")

        y_pred = self.model.predict(self._X_test)
        y_pred = np.clip(y_pred, 0, AQI_CAP)

        self.metrics = {
            "R2":   round(float(r2_score(self._y_test, y_pred)),    4),
            "MAE":  round(float(mean_absolute_error(self._y_test, y_pred)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(self._y_test, y_pred))), 4),
            "n_test": len(self._y_test),
            "feature_cols": self._used_cols,
        }
        logger.info(
            "  Evaluation → R²=%.4f | MAE=%.2f | RMSE=%.2f",
            self.metrics["R2"], self.metrics["MAE"], self.metrics["RMSE"],
        )
        return self.metrics

    # ── 5. Persist ───────────────────────────────────────────────────────────

    def save_model(self) -> None:
        """Saves the trained booster as aqi_model.json."""
        if self.model is None:
            raise RuntimeError("Call .train() before .save_model().")
        self.model.save_model(self.model_path)
        logger.info("  Model saved → %s", self.model_path)

        meta_path = self.model_path.replace(".json", "_meta.json")
        with open(meta_path, "w") as fh:
            json.dump(self.metrics, fh, indent=2)
        logger.info("  Metrics saved → %s", meta_path)

    # ── 6. Convenience wrapper ───────────────────────────────────────────────

    def run(self) -> dict:
        """Full pipeline: load → train → evaluate → save.  Returns metrics."""
        df = self.load_and_prepare()
        self.train(df)
        metrics = self.evaluate()
        self.save_model()
        return metrics
