"""Generate price scenarios using previously trained monthly snapshots."""

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from forecasting.data import load_data
from forecasting.features import get_local_origin
from forecasting.provenance import create_run
from forecasting.provider import price_scenarios

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


def main() -> None:
    """Generate scenarios for one date or a range of dates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--start", required=True, help="First Berlin-local forecast date")
    parser.add_argument("--end", help="Last Berlin-local forecast date (inclusive)")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Compare uncertain hours to actual prices",
    )
    parser.add_argument(
        "--skip-gates",
        action="store_true",
        help="Skip the clean DVC and committed-source checks",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Resolve snapshot inputs and validate the requested forecast dates.
    config_path = args.training_run / "config.json"
    config = json.loads(config_path.read_text())
    days = pd.date_range(args.start, args.end or args.start, freq="D")
    if days.empty:
        raise ValueError("Forecast date range is empty")
    months = sorted({day.strftime("%Y-%m") for day in days})
    snapshots = {
        month: args.training_run / "snapshots" / f"{month}.joblib"
        for month in months
    }

    # Check that the committed code and DVC-tracked data are ready before forecasting.
    data_dir = ROOT / config["data_dir"]
    run = create_run(
        ROOT,
        config_path,
        current_script=Path(__file__),
        kind="forecast",
        skip_gates=args.skip_gates,
    )
    LOG.info("Forecast run: %s", run)

    # Load the selected monthly snapshots and generate each forecast origin.
    data = load_data(data_dir)
    models = {month: joblib.load(path) for month, path in snapshots.items()}
    forecasts = []
    evaluation = []
    probabilities = None
    for day in days:
        month = day.strftime("%Y-%m")
        snapshot = models[month]
        origin = get_local_origin(day.date())
        if snapshot["month"] != month or pd.Timestamp(snapshot["cutoff_utc"]) > origin:
            raise ValueError(f"Snapshot is not valid at {origin}")

        gross, probabilities = price_scenarios(
            snapshot["forecaster"],
            data,
            origin,
            config["scenarios"],
            config["seed"] + day.date().toordinal(),
            config["surcharge_eur_kwh"],
            config["vat"],
        )
        target_day = day.date() + pd.Timedelta(days=2)
        uncertain = (
            pd.DatetimeIndex(gross.index)
            .tz_convert("Europe/Berlin")
            .date
            >= target_day
        )
        gross.insert(0, "is_known", ~uncertain)
        gross.insert(0, "origin", origin.isoformat())
        forecasts.append(gross)

        # Compare uncertain forecast hours with realized prices when requested.
        if args.evaluate:
            prices = data["price_eur_mwh"].reindex(gross.index[uncertain])
            if prices.isna().any():
                raise ValueError(f"Missing realized prices to evaluate {origin}")
            subtotal = prices / 1000 + config["surcharge_eur_kwh"]
            actual = subtotal.where(subtotal <= 0, subtotal * (1 + config["vat"]))
            paths = gross.loc[uncertain, probabilities["scenario"]]
            evaluation.append(
                pd.DataFrame(
                    {
                        "origin": origin.isoformat(),
                        "actual_eur_kwh": actual,
                        "mean_eur_kwh": paths.mean(axis=1),
                        "lower_80": paths.quantile(0.1, axis=1),
                        "upper_80": paths.quantile(0.9, axis=1),
                    }
                )
            )

    # Export forecasts and optional evaluation summaries.
    pd.concat(forecasts).rename_axis("timestamp_utc").to_csv(run / "scenarios.csv")
    if probabilities is None:
        raise ValueError("No forecasts were generated")
    probabilities.to_csv(run / "probabilities.csv", index=False)
    if evaluation:
        results = pd.concat(evaluation).rename_axis("timestamp_utc")
        results.to_csv(run / "evaluation.csv")
        metrics = {
            "mae_eur_kwh": float(
                (results["actual_eur_kwh"] - results["mean_eur_kwh"])
                .abs()
                .mean()
            ),
            "nominal_80_coverage": float(
                (
                    (results["actual_eur_kwh"] >= results["lower_80"])
                    & (results["actual_eur_kwh"] <= results["upper_80"])
                ).mean()
            ),
        }
        (run / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        LOG.info("Evaluation metrics: %s", metrics)

    LOG.info("Generated %s forecasts", len(forecasts))


if __name__ == "__main__":
    main()
