"""Historical gross electricity prices used by the Gärtank controllers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import VecEnv

from forecasting import LOCAL_TZ


def interval_endpoint_prices(
    prices: np.ndarray, start_step: int, end_steps: list[int]
) -> list[float]:
    """Average FMU endpoint prices over each control interval."""
    starts = [start_step, *end_steps[:-1]]
    if any(start < 0 or end <= start or end >= len(prices) for start, end in zip(starts, end_steps)):
        raise ValueError("Price intervals must be nonempty and covered by the episode.")
    return [
        float(np.mean(prices[start + 1 : end + 1]))
        for start, end in zip(starts, end_steps)
    ]


def load_hourly_prices(env: VecEnv, price_file: str) -> pd.DataFrame:
    """Load historical gross EUR/kWh prices with a UTC hourly index."""
    scenario_dir = env.get_attr("path_scenarios")[0]
    if scenario_dir is None:
        raise ValueError("The scenario data directory must be configured for prices.")
    return read_hourly_prices(Path(scenario_dir) / price_file)


def read_hourly_prices(path: str | Path) -> pd.DataFrame:
    """Read a price CSV in EUR/MWh and return EUR/kWh with a UTC index."""
    prices = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")["ENTSOE-DEU-LUX_Price"]
    if prices.index.tz is None:
        prices.index = prices.index.tz_localize(LOCAL_TZ, ambiguous="infer", nonexistent="raise")
    prices.index = prices.index.tz_convert("UTC")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("Historical price timestamps must be unique and ordered.")
    return pd.DataFrame({"price_EUR_per_kWh": pd.to_numeric(prices, errors="raise") / 1000})


def load_episode_prices(
    env: VecEnv, price_file: str, *, hourly_prices: pd.DataFrame | None = None
) -> np.ndarray:
    """Load one gross EUR/kWh price for every FMU timestamp, including the end."""
    scenario_dir = env.get_attr("path_scenarios")[0]
    if scenario_dir is None:
        raise ValueError("The scenario data directory must be configured for prices.")
    start: datetime = env.get_attr("scenario_time_begin")[0]
    sampling_time = float(env.get_attr("sampling_time")[0])
    steps = int(env.get_attr("n_episode_steps")[0])
    timestamps = pd.date_range(start, periods=steps + 1, freq=pd.Timedelta(seconds=sampling_time))
    hours = timestamps.floor("h")
    if hourly_prices is None:
        path = Path(scenario_dir) / price_file
        prices = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")["ENTSOE-DEU-LUX_Price"]
        prices = prices.loc[(prices.index >= hours[0]) & (prices.index <= hours[-1])]
        if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
            raise ValueError("Price timestamps within the episode must be unique and ordered.")
        values = prices.reindex(hours).to_numpy(dtype=float) / 1000
    else:
        utc_hours = hours.tz_localize(LOCAL_TZ).tz_convert("UTC")
        values = hourly_prices["price_EUR_per_kWh"].reindex(utc_hours).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Historical prices must cover every simulation timestamp with finite values.")
    return values


def publish_realized_prices(env: VecEnv, prices: np.ndarray, step: int) -> None:
    """Supply current and next-step prices to the environment's trajectory recorder."""
    if not 0 <= step < len(prices) - 1:
        raise ValueError(f"No realized endpoint price is available for step {step}.")
    env.set_attr("realized_price_EUR_per_kWh", float(prices[step]))
    env.set_attr("endpoint_price_EUR_per_kWh", float(prices[step + 1]))
