"""Plot realised prices against generated price scenarios for one forecast period."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, time, timedelta
from pathlib import Path

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from controller.price_data import read_hourly_prices
from forecasting import LOCAL_TZ
from forecasting.data import load_data
from forecasting.features import get_local_origin
from forecasting.provider import price_scenarios as forecaster_price_scenarios
from forecasting.scenario_reduction import load_price_scenario_config
from forecasting.simulator import PRICE_COLUMN, price_scenarios, published_until

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config" / "price_simulation.json"
LOG = logging.getLogger(__name__)
LABEL_LIMIT = 12


def plot_window(origin: pd.Timestamp, start: date, end: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the UTC plot window from the issue origin through the end of ``end``."""
    if end < start:
        raise ValueError("--end must not be before --start.")
    window_end = pd.Timestamp(datetime.combine(end + timedelta(days=1), time(0)), tz=LOCAL_TZ)
    return origin.tz_convert("UTC"), window_end.tz_convert("UTC")


def build_figure(
    prices: pd.Series,
    scenarios: pd.DataFrame,
    probabilities: pd.DataFrame,
    origin: pd.Timestamp,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    title_period: str,
):
    """Return a matplotlib figure of realised prices and weighted scenarios."""
    weights = probabilities.set_index("scenario")["probability"].reindex(scenarios.columns).to_numpy(float)
    in_window = (scenarios.index >= window_start) & (scenarios.index < window_end)
    scenarios = scenarios.loc[in_window]
    index_local = scenarios.index.tz_convert(LOCAL_TZ)

    fig, ax = plt.subplots(figsize=(12, 5))
    max_weight = weights.max()
    opacity = 0.25 + 0.6 * weights / max_weight
    palette = plt.get_cmap("tab10" if len(weights) <= 10 else "tab20")
    colors = [palette(k % palette.N) for k in range(len(weights))]
    for column, color, alpha in zip(scenarios.columns, colors, opacity):
        ax.step(index_local, scenarios[column].to_numpy(), where="post", color=color, linewidth=1.2, alpha=alpha)

    realised = prices.reindex(scenarios.index).to_numpy(float)
    ax.step(index_local, realised, where="post", color="black", linewidth=1.8, label="Realised price")

    unknown_start = published_until(origin).tz_convert(LOCAL_TZ)
    if unknown_start < index_local[-1]:
        ax.axvspan(unknown_start, index_local[-1], color="grey", alpha=0.12, label="Unknown hours")

    handles, labels = ax.get_legend_handles_labels()
    if len(weights) <= LABEL_LIMIT:
        handles += [
            plt.Line2D([], [], color=c, alpha=a, linewidth=1.2, label=f"{col}: w = {w:.3f}")
            for col, c, a, w in zip(scenarios.columns, colors, opacity, weights)
        ]
    else:
        handles.append(plt.Line2D([], [], color="tab:blue", label=f"{len(weights)} scenario paths (opacity ∝ weight)"))

    ax.set_title(f"Price scenarios {title_period} (issue origin {origin.tz_convert(LOCAL_TZ):%Y-%m-%d %H:%M})")
    ax.set_ylabel("Gross price [EUR/kWh]")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M", tz=LOCAL_TZ))
    ax.grid(alpha=0.3)
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def forecaster_scenarios(
    training_run: Path, config: dict, origin: pd.Timestamp, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate gross scenarios from the forecast snapshot valid at ``origin``."""
    forecast_config = json.loads((training_run / "config.json").read_text(encoding="utf-8"))
    month = origin.tz_convert(LOCAL_TZ).strftime("%Y-%m")
    snapshot = joblib.load(training_run / "snapshots" / f"{month}.joblib")
    if snapshot["month"] != month:
        raise ValueError(f"Snapshot {month} is labelled {snapshot['month']}.")
    if pd.Timestamp(snapshot["cutoff_utc"]) > origin:
        raise ValueError(f"Forecast snapshot {month} is not valid at {origin}.")

    data = load_data(ROOT / forecast_config["data_dir"])
    generator = config["generator"]
    scenarios, probabilities = forecaster_price_scenarios(
        snapshot["model"],
        data,
        origin,
        generator["n_scenarios"],
        seed,
        float(forecast_config["surcharge_EUR_per_kWh"]),
        float(forecast_config["vat_rate"]),
        reduction=config["reduction"],
    )

    negative = int((scenarios < 0).to_numpy().sum())
    if negative and generator.get("negative_price_policy", "floor_zero") == "reject":
        raise ValueError(f"{negative} forecast gross prices are negative.")
    return scenarios.clip(lower=0), probabilities


def generate_scenarios(
    source: str, hourly: pd.DataFrame, config: dict, origin: pd.Timestamp, training_run: Path | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate scenarios from the selected source using the controller's seed."""
    seed = config["generator"]["seed"] + origin.date().toordinal()
    if source == "forecaster":
        if training_run is None:
            raise ValueError("The forecaster source requires a training run.")
        return forecaster_scenarios(training_run, config, origin, seed)
    generator = {**config["generator"], "seed": seed}
    return price_scenarios(
        None,
        hourly,
        origin,
        surcharge_EUR_per_kWh=0,
        vat_rate=0,
        price_basis="gross",
        reduction=config["reduction"],
        **generator,
    )


def generate_and_plot(
    prices_path: Path,
    config_path: Path,
    start: date,
    end: date,
    output: Path,
    source: str = "oracle",
    training_run: Path | None = None,
) -> Path:
    """Generate scenarios for ``start`` and save a PNG covering ``start``..``end``."""
    config = load_price_scenario_config(config_path)
    hourly = read_hourly_prices(prices_path)
    origin = get_local_origin(start)
    window_start, window_end = plot_window(origin, start, end)

    scenarios, probabilities = generate_scenarios(source, hourly, config, origin, training_run)
    generated_end = scenarios.index[-1] + pd.Timedelta(hours=1)
    if window_end > generated_end:
        raise ValueError(
            f"--end {end} is outside the generated window, which ends at {generated_end.tz_convert(LOCAL_TZ):%Y-%m-%d %H:%M}."
        )

    prices = hourly[PRICE_COLUMN]
    title_period = f"{start} to {end} ({source})"
    fig = build_figure(prices, scenarios, probabilities, origin, window_start, window_end, title_period)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    LOG.info("Saved %s", output)
    return output


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=_parse_date, required=True, help="Issue date (local), origin 13:00")
    parser.add_argument("--end", type=_parse_date, required=True, help="Last local date to plot (inclusive)")
    parser.add_argument("--prices", type=Path, required=True, help="Realised price CSV (controller price_file)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Price scenario JSON config")
    parser.add_argument("--source", choices=("oracle", "forecaster"), default="oracle", help="Scenario source")
    parser.add_argument("--training-run", type=Path, help="Forecast training run (required for forecaster)")
    parser.add_argument("--output", type=Path, help="PNG path (default: results/price_scenarios_<source>_<start>_<end>.png)")
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.source == "forecaster" and args.training_run is None:
        parser.error("--training-run is required when --source is forecaster.")
    output = args.output or ROOT / "results" / f"price_scenarios_{args.source}_{args.start}_{args.end}.png"
    generate_and_plot(args.prices, args.config, args.start, args.end, output, args.source, args.training_run)


if __name__ == "__main__":
    main()
