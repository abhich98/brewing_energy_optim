"""Generate price scenarios using previously trained monthly snapshots."""

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from forecasting.data import load_data
from forecasting.features import get_local_origin, make_features
from forecasting.metrics import (
    mean_absolute_error_EUR_per_MWh,
    to_gross_EUR_per_kWh,
    weighted_mean,
    weighted_quantile,
)
from forecasting.provenance import create_run
from forecasting.provider import price_scenarios

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


def _add_month_and_lead_day(evaluation: pd.DataFrame) -> pd.DataFrame:
    """Add target-month and lead-day columns using Europe/Berlin local dates."""
    target_times = pd.DatetimeIndex(evaluation.index).tz_convert("Europe/Berlin")
    origins = pd.to_datetime(evaluation["origin"], utc=True).dt.tz_convert(
        "Europe/Berlin"
    )
    return evaluation.assign(
        target_month=target_times.strftime("%Y-%m"),
        lead_day=[
            (target.date() - origin.date()).days
            for target, origin in zip(target_times, origins, strict=True)
        ],
    )


def plot_monthly_mae(evaluation: pd.DataFrame, output_path: Path) -> None:
    """Save monthly gross-price MAE lines for D+2 and D+3.

    Args:
        evaluation: Rows indexed by UTC target timestamps, with timezone-aware
            origins and actual and mean gross prices in EUR/MWh.
        output_path: Destination PNG path.

    Returns:
        None. The image groups targets by month in Europe/Berlin time.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = _add_month_and_lead_day(evaluation).assign(
        absolute_error_EUR_per_MWh=(
            evaluation["actual_gross_EUR_per_MWh"]
            - evaluation["mean_gross_EUR_per_MWh"]
        ).abs()
    )
    monthly_mae = (
        results[results["lead_day"].isin((2, 3))]
        .groupby(["target_month", "lead_day"])["absolute_error_EUR_per_MWh"]
        .mean()
        .unstack()
        .reindex(columns=[2, 3])
    )
    if monthly_mae.empty:
        raise ValueError("No D+2 or D+3 evaluation rows are available to plot")

    figure, axis = plt.subplots(figsize=(10, 5))
    for lead_day in (2, 3):
        if lead_day in monthly_mae:
            axis.plot(
                monthly_mae.index,
                monthly_mae[lead_day],
                marker="o",
                label=f"D+{lead_day}",
            )
    axis.set(
        title="Monthly forecast MAE by lead day",
        xlabel="Target month (Europe/Berlin)",
        ylabel="MAE (EUR/MWh, gross)",
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_monthly_coverage(evaluation: pd.DataFrame, output_path: Path) -> None:
    """Save monthly empirical 80% interval coverage for D+2 and D+3.

    Args:
        evaluation: Forecast evaluation rows indexed by UTC target timestamps.
        output_path: Destination PNG path.

    Returns:
        None. Targets are grouped by Europe/Berlin month and local lead day.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    results = _add_month_and_lead_day(evaluation).assign(
        covered_80=(
            evaluation["actual_gross_EUR_per_MWh"]
            .ge(evaluation["lower_80_EUR_per_MWh"])
            & evaluation["actual_gross_EUR_per_MWh"].le(
                evaluation["upper_80_EUR_per_MWh"]
            )
        )
    )
    monthly_coverage = (
        results[results["lead_day"].isin((2, 3))]
        .groupby(["target_month", "lead_day"])["covered_80"]
        .mean()
        .unstack()
        .reindex(columns=[2, 3])
    )
    if monthly_coverage.empty:
        raise ValueError("No D+2 or D+3 evaluation rows are available to plot")

    figure, axis = plt.subplots(figsize=(10, 5))
    for lead_day in (2, 3):
        if lead_day in monthly_coverage:
            axis.plot(
                monthly_coverage.index,
                monthly_coverage[lead_day],
                marker="o",
                label=f"D+{lead_day}",
            )
    axis.axhline(0.8, color="black", linestyle="--", label="Nominal 80% target")
    axis.set(
        title="Monthly empirical 80% interval coverage by lead day",
        xlabel="Target month (Europe/Berlin)",
        ylabel="Empirical coverage",
        ylim=(0, 1),
    )
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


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
        "--plot",
        action="store_true",
        help="Save monthly D+2/D+3 MAE and coverage plots (requires --evaluate)",
    )
    parser.add_argument(
        "--skip-gates",
        action="store_true",
        help="Skip the clean DVC and committed-source checks",
    )
    args = parser.parse_args()

    if args.plot and not args.evaluate:
        parser.error("--plot requires --evaluate")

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
        extra={
            "training_run": str(args.training_run),
            "training_manifest": json.loads((args.training_run / "manifest.json").read_text()),
            "start": args.start,
            "end": args.end,
            "evaluate": args.evaluate,
            "plot": args.plot,
        },
    )
    LOG.info("Forecast run: %s", run)

    # Load the selected monthly snapshots and generate each forecast origin.
    data = load_data(data_dir)
    models = {month: joblib.load(path) for month, path in snapshots.items()}
    forecasts = []
    evaluation = []
    probability_tables = []
    for day in days:
        month = day.strftime("%Y-%m")
        snapshot = models[month]
        origin = get_local_origin(day.date())
        if snapshot["month"] != month or pd.Timestamp(snapshot["cutoff_utc"]) > origin:
            raise ValueError(f"Snapshot is not valid at {origin}")

        gross_prices_EUR_per_kWh, probabilities = price_scenarios(
            snapshot["model"],
            data,
            origin,
            config["scenarios"],
            config["seed"] + day.date().toordinal(),
            config["surcharge_EUR_per_kWh"],
            config["vat_rate"],
        )
        target_day = day.date() + pd.Timedelta(days=2)
        uncertain = (
            pd.DatetimeIndex(gross_prices_EUR_per_kWh.index)
            .tz_convert("Europe/Berlin")
            .date
            >= target_day
        )
        gross_prices_EUR_per_kWh.insert(0, "is_known", ~uncertain)
        gross_prices_EUR_per_kWh.insert(0, "origin", origin.isoformat())
        forecasts.append(gross_prices_EUR_per_kWh)
        probability_tables.append(probabilities.assign(origin=origin.isoformat()))

        # Compare uncertain forecast hours with realized prices when requested.
        if args.evaluate:
            prices_net_EUR_per_MWh = data["price_EUR_per_MWh"].reindex(
                gross_prices_EUR_per_kWh.index[uncertain]
            )
            if prices_net_EUR_per_MWh.isna().any():
                raise ValueError(f"Missing realized prices to evaluate {origin}")
            actual_gross_EUR_per_MWh = to_gross_EUR_per_kWh(
                prices_net_EUR_per_MWh,
                config["surcharge_EUR_per_kWh"],
                config["vat_rate"],
            ) * 1000
            price_trajectories_gross_EUR_per_MWh = (
                gross_prices_EUR_per_kWh.loc[
                    uncertain, probabilities["scenario"]
                ]
                * 1000
            )
            features = make_features(data, origin)
            point_gross_EUR_per_MWh = to_gross_EUR_per_kWh(
                pd.Series(snapshot["model"].predict(features), index=features.index),
                config["surcharge_EUR_per_kWh"],
                config["vat_rate"],
            ).mul(1000).reindex(actual_gross_EUR_per_MWh.index)
            if point_gross_EUR_per_MWh.isna().any():
                raise ValueError(f"Missing point forecasts to evaluate {origin}")
            values = price_trajectories_gross_EUR_per_MWh.to_numpy(dtype=float)
            weights = probabilities["probability"].to_numpy(dtype=float)
            evaluation.append(
                pd.DataFrame(
                    {
                        "origin": origin.isoformat(),
                        "actual_gross_EUR_per_MWh": actual_gross_EUR_per_MWh,
                        "point_gross_EUR_per_MWh": point_gross_EUR_per_MWh,
                        "mean_gross_EUR_per_MWh": weighted_mean(values, weights),
                        "lower_80_EUR_per_MWh": weighted_quantile(values, weights, 0.1),
                        "upper_80_EUR_per_MWh": weighted_quantile(values, weights, 0.9),
                    },
                    index=actual_gross_EUR_per_MWh.index,
                )
            )

    # Export forecasts and optional evaluation summaries.
    pd.concat(forecasts).rename_axis("timestamp_utc").to_csv(run / "scenarios.csv")
    if not probability_tables:
        raise ValueError("No forecasts were generated")
    pd.concat(probability_tables).to_csv(run / "probabilities.csv", index=False)
    if evaluation:
        results = pd.concat(evaluation).rename_axis("timestamp_utc")
        results.to_csv(run / "evaluation.csv")
        metrics = {
            "point_mae_EUR_per_MWh": mean_absolute_error_EUR_per_MWh(
                results["actual_gross_EUR_per_MWh"],
                results["point_gross_EUR_per_MWh"],
            ),
            "scenario_mean_mae_EUR_per_MWh": mean_absolute_error_EUR_per_MWh(
                results["actual_gross_EUR_per_MWh"],
                results["mean_gross_EUR_per_MWh"],
            ),
            "nominal_80_coverage": float(
                (
                    (
                        results["actual_gross_EUR_per_MWh"]
                        >= results["lower_80_EUR_per_MWh"]
                    )
                    & (
                        results["actual_gross_EUR_per_MWh"]
                        <= results["upper_80_EUR_per_MWh"]
                    )
                ).mean()
            ),
        }
        (run / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        LOG.info("Evaluation metrics: %s", metrics)
        if args.plot:
            mae_plot_path = run / "monthly_mae_by_lead_day.png"
            coverage_plot_path = run / "monthly_coverage_by_lead_day.png"
            plot_monthly_mae(results, mae_plot_path)
            plot_monthly_coverage(results, coverage_plot_path)
            LOG.info("Saved monthly MAE plot: %s", mae_plot_path)
            LOG.info("Saved monthly coverage plot: %s", coverage_plot_path)

    LOG.info("Generated %s forecasts", len(forecasts))


if __name__ == "__main__":
    main()
