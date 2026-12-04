"""Run an open-loop stochastic SCIP cooling validation from forecast scenarios. Gross prices are required."""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from cooling_model.milp import CoolingConfig
from cooling_model.stochastic_milp import StochasticCoolingConfig
from cooling_model.stochastic_milp_scip import SCIPCoolingResult, SCIPStochasticCoolingOptimizer

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScenarioPrices:
    """Aligned hourly gross scenario prices and flooring metadata."""

    timestamps: pd.DatetimeIndex
    names: list[str]
    probabilities: list[float]
    gross_EUR_per_kWh: pd.DataFrame
    first_stage_intervals: int
    floored_prices: int


def _load_probabilities(path: Path, names: list[str]) -> list[float]:
    """Read and normalize the probabilities of the selected scenarios."""
    frame = pd.read_csv(path)
    if not {"scenario", "probability"}.issubset(frame.columns):
        raise ValueError("Probabilities CSV must contain scenario and probability columns.")
    
    selected = frame[frame["scenario"].isin(names)]
    if selected["scenario"].duplicated().any() or set(selected["scenario"]) != set(names):
        raise ValueError("Probabilities must contain exactly one entry for each selected scenario.")

    values = pd.to_numeric(selected.set_index("scenario").loc[names, "probability"], errors="raise").astype(float)
    total = sum(values)
    if not values.map(math.isfinite).all() or (values < 0).any() or not math.isfinite(total) or total <= 0:
        raise ValueError("Selected scenario probabilities must be finite, nonnegative, and sum to a positive value.")
    LOG.info("Normalizing selected scenario probabilities (sum=%s).", total)
    
    return (values / total).to_list()


def load_scenario_prices(config: dict, root: Path = ROOT) -> ScenarioPrices:
    """Load already-gross hourly prices and validate the shared known-price prefix."""
    horizon = config["horizon_hours"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon_hours must be a positive integer.")

    policy = config["negative_price_policy"]
    if policy not in {"floor_zero", "reject"}:
        raise ValueError("negative_price_policy must be 'floor_zero' or 'reject'.")

    frame = pd.read_csv(root / config["scenarios_csv"])
    required = {"timestamp_utc", "origin", "is_known", "scenario_000"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Scenario CSV is missing columns: {sorted(required - set(frame.columns))}")
    names = sorted(column for column in frame.columns if column.startswith("scenario_"))
    origin = config["forecast_origin"]
    origin_time = pd.Timestamp(origin)
    if origin_time.tzinfo is None:
        raise ValueError("forecast_origin must include a timezone.")
    frame = frame.loc[frame["origin"] == origin].copy()
    if frame.empty:
        raise ValueError(f"Forecast origin {origin!r} is not present in the scenario CSV.")

    parsed_timestamps = frame["timestamp_utc"].map(pd.Timestamp)
    if parsed_timestamps.map(lambda timestamp: timestamp.tzinfo is None).any():
        raise ValueError("Scenario timestamps must include a timezone.")
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="raise")
    frame = frame.sort_values("timestamp_utc").reset_index(drop=True)

    if len(frame) < horizon:
        raise ValueError(f"Forecast origin has {len(frame)} hours, fewer than the requested {horizon}.")
    frame = frame.iloc[:horizon].copy()
    timestamps = pd.DatetimeIndex(frame["timestamp_utc"])
    expected = pd.date_range(origin_time.tz_convert("UTC"), periods=horizon, freq="h")
    if not timestamps.equals(expected):
        raise ValueError("Selected scenario timestamps must be unique, hourly, and start at the forecast origin.")

    known = frame["is_known"].astype(str)
    first_stage = int((known == "True").sum())
    if first_stage == 0 or not (known.iloc[:first_stage] == "True").all() or not (
        known.iloc[first_stage:] == "False"
    ).all():
        raise ValueError("Known prices must form a nonempty prefix of the selected horizon.")

    gross_prices = frame[names].apply(pd.to_numeric, errors="raise").astype(float)
    if not gross_prices.map(math.isfinite).to_numpy().all():
        raise ValueError("Scenario prices must be finite.")
    known_values = gross_prices.loc[:first_stage - 1, names]
    inconsistent = int(known_values.ne(known_values["scenario_000"], axis="index").to_numpy().sum())
    if inconsistent:
        raise ValueError(f"{inconsistent} known-stage scenario prices are inconsistent with scenario_000.")

    # Check for negative scenario prices and handle according to policy.
    floored = int((gross_prices < 0).to_numpy().sum())
    if floored and policy == "reject":
        raise ValueError(f"{floored} gross scenario prices are negative.")
    if floored:
        LOG.warning("Floored %s negative gross scenario prices to zero.", floored)
        gross_prices = gross_prices.clip(lower=0)

    probabilities = _load_probabilities(root / config["probabilities_csv"], names)
    return ScenarioPrices(timestamps, names, probabilities, gross_prices, first_stage, floored)


def build_config(config: dict, prices: ScenarioPrices) -> StochasticCoolingConfig:
    """Construct the stochastic model inputs for the selected hourly horizon."""
    n = len(prices.timestamps)
    physical = CoolingConfig(
        **config["physical"],
        prices_EUR_per_kWh=prices.gross_EUR_per_kWh["scenario_000"].tolist(),
        solver_name="scip",
        interval_durations_s=[3600.0] * n,
    )
    return StochasticCoolingConfig(
        physical=physical,
        prices_EUR_per_kWh=[prices.gross_EUR_per_kWh[name].tolist() for name in prices.names],
        probabilities=prices.probabilities,
        first_stage_intervals=prices.first_stage_intervals,
        deadline_state=config["deadline_state"],
    )


def _summary(config: dict, prices: ScenarioPrices, result: SCIPCoolingResult) -> dict:
    """Collect solver outcome and input metadata for the output summary."""
    return {
        "config": config,
        "first_stage_intervals": prices.first_stage_intervals,
        "negative_gross_prices_floored": prices.floored_prices,
        "scenario_probabilities": dict(zip(prices.names, prices.probabilities)),
        "status": result.status,
        "accepted": result.accepted,
        "objective_EUR": result.objective_EUR,
        "dual_bound_EUR": result.dual_bound_EUR,
        "relative_gap_ratio": result.relative_gap,
        "warm_start_submitted": result.warm_start_submitted,
        "witness_state": dict(zip(prices.names, result.witness_state)) if result.witness_state is not None else None,
    }

def _schedule(prices: ScenarioPrices, stochastic: StochasticCoolingConfig, result: SCIPCoolingResult) -> pd.DataFrame:
    """Construct interval rows for an accepted solution."""
    if result.temperature_K is None or result.cooling_on is None or result.power_kW is None:
        raise RuntimeError("Accepted SCIP solution is missing trajectories.")

    rows = []
    for s, name in enumerate(prices.names):
        for t, timestamp in enumerate(prices.timestamps):
            power = result.power_kW[s][t]
            gross = float(prices.gross_EUR_per_kWh.loc[t, name])
            rows.append({
                "scenario": name,
                "probability": prices.probabilities[s],
                "interval": t,
                "timestamp_utc": timestamp.isoformat(),
                "is_first_stage": t < prices.first_stage_intervals,
                "gross_price_EUR_per_kWh": gross,
                "temperature_start_K": result.temperature_K[s][t],
                "temperature_end_K": result.temperature_K[s][t + 1],
                "cooling_on": result.cooling_on[s][t],
                "thermal_power_kW": power,
                "electricity_kWh": power / stochastic.physical.eer,
                "cost_EUR": gross * power / stochastic.physical.eer,
            })
    return pd.DataFrame(rows)


def run(config: dict, output: Path, root: Path = ROOT) -> None:
    """Solve the selected scenarios and save a summary and accepted schedules."""
    prices = load_scenario_prices(config, root)
    stochastic = build_config(config, prices)
    optimizer = SCIPStochasticCoolingOptimizer(stochastic, **config["solver"])
    model = optimizer.build()
    output.mkdir(parents=True, exist_ok=False)
    LOG.info(
        "Solving %s scenarios across %s hours, including %s shared first-stage hours.",
        len(prices.names), len(prices.timestamps), prices.first_stage_intervals,
    )
    result = optimizer.solve(model)
    summary = _summary(config, prices, result)
    if not result.accepted:
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        raise RuntimeError(f"SCIP did not return an accepted solution (status={result.status}); see {output / 'summary.json'}.")

    _schedule(prices, stochastic, result).to_csv(output / "schedule.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    LOG.info("Accepted SCIP result: status=%s, objective=%.4f EUR; saved to %s", result.status, result.objective_EUR, output)


def main() -> None:
    """Parse command-line options and run the configured validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/stochastic_cooling_scip_open_loop_validation.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output_dir or (
        ROOT / "results/stochastic_cooling_scip"
        / f"open-loop-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    )
    run(config, output)


if __name__ == "__main__":
    main()
