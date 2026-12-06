"""Tune and validate price forecasters and create monthly model snapshots."""

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from forecasting import LOCAL_TZ
from forecasting.data import load_data
from forecasting.features import training_features
from forecasting.model import candidate_parameters, evaluate, fit_model, set_calibration
from forecasting.provenance import create_run

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


def end_of_day(day: str) -> pd.Timestamp:
    """Return the last hour of the specified local calendar day in UTC."""
    return (
        pd.Timestamp(day, tz=LOCAL_TZ) + pd.DateOffset(days=1)
    ).tz_convert("UTC") - pd.Timedelta(hours=1)


def main() -> None:
    """Run the configured chronological tuning, holdout and snapshot workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/price_forecasting.json"
    )
    parser.add_argument(
        "--skip-gates",
        action="store_true",
        help="Skip the clean DVC and committed-source checks",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Validate the expanding-window schedule before starting the training run.
    config = json.loads(args.config.read_text())
    windows = config["validation_windows"]
    if len(windows) != 3:
        raise ValueError("Exactly two tuning windows and one holdout window are required")
    for index, window in enumerate(windows):
        if not window["train_end"] < window["start"] <= window["end"]:
            raise ValueError(f"Invalid chronological window: {window}")
        if index and (
            window["train_end"] <= windows[index - 1]["train_end"]
            or window["start"] <= windows[index - 1]["end"]
        ):
            raise ValueError("Validation windows must expand without overlapping")
    if config["validation_stride_days"] < 1:
        raise ValueError("Validation stride must be at least one day")

    # Run provenance checks before loading data or fitting any models.
    data_dir = ROOT / config["data_dir"]
    run = create_run(
        ROOT,
        args.config,
        current_script=Path(__file__),
        kind="training",
        skip_gates=args.skip_gates,
    )
    LOG.info("Training run: %s", run)

    # Prepare the historical feature table once for all validation windows.
    data = load_data(data_dir)
    start = pd.Timestamp(config["training_start"], tz=LOCAL_TZ).tz_convert("UTC")
    features = training_features(data, start, data.index[-1])

    # Select hyperparameters using only the first two validation windows.
    best_score = float("inf")
    best_params = None
    best_residuals = None
    scores = []
    for params in candidate_parameters(config):
        fold_results = []
        fold_metrics = []
        for window in windows[:2]:
            model = fit_model(data, features, end_of_day(window["train_end"]), params)
            result, metrics = evaluate(
                model,
                data,
                pd.Timestamp(window["start"]).date(),
                pd.Timestamp(window["end"]).date(),
                config["validation_stride_days"],
                surcharge_EUR_per_kWh=config["surcharge_EUR_per_kWh"],
                vat_rate=config["vat_rate"],
            )
            fold_results.append(result)
            fold_metrics.append(metrics)
        score = sum(
            item["mae_EUR_per_MWh"] for item in fold_metrics
        ) / len(fold_metrics)
        scores.append(
            {
                "parameters": params,
                "folds": fold_metrics,
                "mean_mae_EUR_per_MWh": score,
            }
        )
        LOG.info("Candidate %s: MAE %.3f EUR/MWh (gross)", params, score)
        if score < best_score:
            best_score, best_params = score, params
            best_residuals = pd.concat(fold_results)
    if best_params is None or best_residuals is None:
        raise ValueError("No tuning candidates were configured")
    (run / "tuning.json").write_text(json.dumps(scores, indent=2) + "\n")

    # Evaluate the selected model on the untouched third window.
    holdout = windows[2]
    model = fit_model(data, features, end_of_day(holdout["train_end"]), best_params)
    set_calibration(model, best_residuals)
    holdout_predictions, holdout_metrics = evaluate(
        model,
        data,
        pd.Timestamp(holdout["start"]).date(),
        pd.Timestamp(holdout["end"]).date(),
        config["validation_stride_days"],
        surcharge_EUR_per_kWh=config["surcharge_EUR_per_kWh"],
        vat_rate=config["vat_rate"],
    )
    holdout_predictions.to_csv(run / "holdout_predictions.csv")
    (run / "holdout_metrics.json").write_text(
        json.dumps(holdout_metrics, indent=2) + "\n"
    )
    calibration = pd.concat([best_residuals, holdout_predictions])
    set_calibration(model, calibration)
    model.residual_paths.to_csv(run / "residual_paths.csv")
    calibration.to_csv(run / "calibration_residuals.csv")

    # Save monthly models using data available before each 2025 month begins.
    snapshots = run / "snapshots"
    snapshots.mkdir()
    for month in config["snapshot_months"]:
        cutoff = pd.Timestamp(month + "-01", tz=LOCAL_TZ).tz_convert("UTC")
        if not "2025-01" <= month <= "2025-12" or cutoff <= end_of_day(holdout["end"]):
            raise ValueError("Snapshots must be in 2025 after the calibration period")
        model = fit_model(data, features, cutoff - pd.Timedelta(hours=1), best_params)
        set_calibration(model, calibration)
        joblib.dump(
            {
                "model": model,
                "month": month,
                "cutoff_utc": cutoff.isoformat(),
                "parameters": best_params,
                "calibration_end": holdout["end"],
            },
            snapshots / f"{month}.joblib",
        )
        LOG.info("Saved snapshot %s", month)

    LOG.info("Holdout metrics: %s", holdout_metrics)


if __name__ == "__main__":
    main()
