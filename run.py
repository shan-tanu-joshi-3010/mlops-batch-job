#!/usr/bin/env python3
"""
MLOps Batch Job - Task 0 Technical Assessment
Loads OHLCV data, computes rolling mean on close, generates binary signal,
and outputs structured metrics JSON + detailed logs.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to both file and stdout."""
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="MLOps batch job: rolling mean signal generator"
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    return parser.parse_args()


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate YAML config."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file must contain a YAML mapping (dictionary)")

    required_fields = ["seed", "window", "version"]
    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing required config field: '{field}'")

    # Validate types
    if not isinstance(config["seed"], int):
        raise ValueError(f"'seed' must be an integer, got {type(config['seed']).__name__}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {config['window']}")
    if not isinstance(config["version"], str):
        raise ValueError(f"'version' must be a string, got {type(config['version']).__name__}")

    logger.info(
        "Config loaded and validated — seed=%d, window=%d, version=%s",
        config["seed"],
        config["window"],
        config["version"],
    )
    return config


def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate CSV dataset."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Check that the file is non-empty
    if path.stat().st_size == 0:
        raise ValueError("Input file is empty")

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {e}") from e

    if df.empty:
        raise ValueError("Input CSV has no data rows")

    if "close" not in df.columns:
        raise ValueError(
            f"Missing required column 'close'. Available columns: {list(df.columns)}"
        )

    logger.info("Dataset loaded — %d rows, columns: %s", len(df), list(df.columns))
    return df


def compute_rolling_mean(
    df: pd.DataFrame, window: int, logger: logging.Logger
) -> pd.Series:
    """Compute rolling mean on 'close' column.

    The first (window-1) rows will have NaN values since there aren't enough
    preceding data points to fill the window. These NaN rows are excluded
    from signal computation.
    """
    rolling_mean = df["close"].rolling(window=window).mean()
    nan_count = rolling_mean.isna().sum()
    logger.info(
        "Rolling mean computed — window=%d, %d valid rows, %d NaN rows (excluded from signal)",
        window,
        len(rolling_mean) - nan_count,
        nan_count,
    )
    return rolling_mean


def generate_signal(
    df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger
) -> pd.Series:
    """Generate binary signal: 1 if close > rolling_mean, else 0.

    Rows where rolling_mean is NaN are assigned signal = 0.
    """
    signal = (df["close"] > rolling_mean).astype(int)
    # NaN comparisons produce False → 0, which is correct behavior
    signal_count = signal.sum()
    logger.info(
        "Signal generated — %d signals=1, %d signals=0",
        signal_count,
        len(signal) - signal_count,
    )
    return signal


def write_metrics(
    output_path: str, metrics: dict, logger: logging.Logger
) -> None:
    """Write metrics to JSON file."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics written to %s", output_path)


def write_error_metrics(
    output_path: str, version: str, error_message: str
) -> None:
    """Write error metrics JSON when processing fails."""
    metrics = {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def main() -> int:
    """Main entry point."""
    args = parse_args()
    start_time = time.time()

    # Setup logging
    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("JOB STARTED")
    logger.info("=" * 60)

    version = "unknown"

    try:
        # Step 1: Load + validate config
        logger.info("Step 1: Loading configuration...")
        config = load_config(args.config, logger)
        version = config["version"]

        # Set random seed for reproducibility
        np.random.seed(config["seed"])
        logger.info("Random seed set to %d", config["seed"])

        # Step 2: Load + validate dataset
        logger.info("Step 2: Loading dataset...")
        df = load_data(args.input, logger)

        # Step 3: Compute rolling mean
        logger.info("Step 3: Computing rolling mean...")
        rolling_mean = compute_rolling_mean(df, config["window"], logger)

        # Step 4: Generate signal
        logger.info("Step 4: Generating signal...")
        signal = generate_signal(df, rolling_mean, logger)

        # Step 5: Compute metrics
        logger.info("Step 5: Computing metrics...")
        elapsed_ms = round((time.time() - start_time) * 1000)

        # Signal rate: only count rows where rolling_mean is valid (not NaN)
        valid_mask = rolling_mean.notna()
        valid_signals = signal[valid_mask]
        signal_rate = round(float(valid_signals.mean()), 4)

        metrics = {
            "version": version,
            "rows_processed": len(df),
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": elapsed_ms,
            "seed": config["seed"],
            "status": "success",
        }

        logger.info("Metrics summary:")
        logger.info("  rows_processed: %d", metrics["rows_processed"])
        logger.info("  signal_rate:    %.4f", metrics["value"])
        logger.info("  latency_ms:     %d", metrics["latency_ms"])

        # Step 6: Write metrics
        write_metrics(args.output, metrics, logger)

        # Print final metrics to stdout
        print(json.dumps(metrics, indent=2))

        logger.info("=" * 60)
        logger.info("JOB COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        return 0

    except Exception as e:
        logger.error("JOB FAILED: %s", str(e), exc_info=True)
        write_error_metrics(args.output, version, str(e))
        logger.info("Error metrics written to %s", args.output)
        logger.info("=" * 60)
        logger.info("JOB COMPLETED WITH ERROR")
        logger.info("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
