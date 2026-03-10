"""
train_model.py
──────────────
Entry point for training the Spatiotemporal AQI XGBoost model.

Usage
─────
    python train_model.py
    python train_model.py --dataset path/to/data.csv --model output/aqi_model.json
"""

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train_model")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the Spatiotemporal AQI XGBoost model."
    )
    parser.add_argument(
        "--dataset", "-d",
        default=None,
        help="Path to ULTIMATE_XGBOOST_DATASET.csv (default: auto-detect in cwd)",
    )
    parser.add_argument(
        "--model", "-m",
        default=None,
        help="Output path for aqi_model.json (default: cwd/aqi_model.json)",
    )
    args = parser.parse_args()

    # Deferred import so logging is configured first
    from aqi_trainer import AQITrainer
    from aqi_config  import DATASET_PATH, MODEL_PATH

    dataset_path = args.dataset or DATASET_PATH
    model_path   = args.model   or MODEL_PATH

    logger.info("=" * 60)
    logger.info("  Spatiotemporal Synthetic AQI — Model Training")
    logger.info("=" * 60)
    logger.info("  Dataset : %s", dataset_path)
    logger.info("  Model   : %s", model_path)
    logger.info("=" * 60)

    trainer = AQITrainer(dataset_path=dataset_path, model_path=model_path)
    metrics = trainer.run()

    logger.info("")
    logger.info("═" * 40)
    logger.info("  TRAINING COMPLETE")
    logger.info("  R²   : %.4f", metrics["R2"])
    logger.info("  MAE  : %.2f AQI units", metrics["MAE"])
    logger.info("  RMSE : %.2f AQI units", metrics["RMSE"])
    logger.info("  Test samples : %d", metrics["n_test"])
    logger.info("  Model saved  : %s", model_path)
    logger.info("═" * 40)


if __name__ == "__main__":
    main()
