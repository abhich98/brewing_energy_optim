"""Oracle-backed synthetic gross-price scenarios for controlled MPC experiments."""

from __future__ import annotations

from datetime import timedelta
import logging
from math import isfinite, pi, sqrt
from typing import Any

import numpy as np
import pandas as pd

from . import LOCAL_TZ
from .features import get_local_origin
from .metrics import to_gross_EUR_per_kWh


LOG = logging.getLogger(__name__)
PRICE_COLUMN = "price_EUR_per_kWh"


def published_until(origin: pd.Timestamp) -> pd.Timestamp:
    """Return the exclusive UTC end of prices published at the local origin."""
    if origin.tzinfo is None:
        raise ValueError("Scenario origin must include a timezone.")
    local = origin.tz_convert(LOCAL_TZ)
    days = 2 if (local.hour, local.minute, local.second) >= (13, 0, 0) else 1
    return pd.Timestamp(local.date() + timedelta(days=days), tz=LOCAL_TZ).tz_convert("UTC")


def price_scenarios(
    forecaster: Any,
    data: pd.DataFrame,
    origin: pd.Timestamp,
    n_scenarios: int,
    seed: int,
    surcharge_EUR_per_kWh: float,
    vat_rate: float,
    *,
    mae_EUR_per_kWh: float,
    forecast_mean_mae_EUR_per_kWh: float = 0.0,
    jump_probability: float = 0.0,
    jump_size_EUR_per_kWh: float = 0.0,
    negative_price_policy: str = "floor_zero",
    price_basis: str = "net",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return provider-shaped scenarios based on realized future prices.

    Args:
        origin: Timezone-aware forecast timestamp. It is converted to UTC for
                data alignment and must represent 13:00 Europe/Berlin.
        forecast_mean_mae_EUR_per_kWh: Expected absolute Gaussian error of
            the hourly forecast mean in gross EUR/kWh, before price flooring.
            Each error is shared by all scenarios for that unknown hour.
        Check provider for information about remaining arguments and their meaning.

    Scenario Gaussian MAE is relative to the perturbed mean, before jumps and
    price flooring. ``data`` is hourly,
    timezone-aware, and indexed by UTC-equivalent instants; it contains either
    ``price_EUR_per_MWh`` (net) or ``price_EUR_per_kWh`` (gross).
    ``forecaster`` is unused and is accepted for provider interface compatibility.
    """

    del forecaster
    if isinstance(n_scenarios, bool) or not isinstance(n_scenarios, int) or n_scenarios < 1:
        raise ValueError("n_scenarios must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    parameters = (
        mae_EUR_per_kWh, forecast_mean_mae_EUR_per_kWh, jump_probability,
        jump_size_EUR_per_kWh, surcharge_EUR_per_kWh, vat_rate,
    )
    if not all(isfinite(value) for value in parameters):
        raise ValueError("Scenario parameters must be finite.")
    if (
        mae_EUR_per_kWh < 0 or forecast_mean_mae_EUR_per_kWh < 0
        or jump_size_EUR_per_kWh < 0 or surcharge_EUR_per_kWh < 0 or vat_rate < 0
    ):
        raise ValueError("MAE, jump size, surcharge and VAT must be nonnegative.")
    if not 0 <= jump_probability <= 1:
        raise ValueError("jump_probability must be between zero and one.")
    if negative_price_policy not in {"floor_zero", "reject"}:
        raise ValueError("negative_price_policy must be 'floor_zero' or 'reject'.")
    if price_basis not in {"net", "gross"}:
        raise ValueError("price_basis must be 'net' or 'gross'.")
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.tz is None or not data.index.is_unique:
        raise ValueError("Price data must have a unique timezone-aware DatetimeIndex.")
    origin = pd.Timestamp(origin)
    if origin.tzinfo is None:
        raise ValueError("Scenario origin must include a timezone.")

    origin_local = origin.tz_convert(LOCAL_TZ)
    period_start = get_local_origin(origin_local.date()).tz_convert("UTC")
    period_end = pd.Timestamp(origin_local.date() + timedelta(days=4), tz=LOCAL_TZ).tz_convert("UTC")

    index = pd.date_range(period_start, period_end, freq="h", inclusive="left")
    if PRICE_COLUMN not in data:
        raise ValueError(f"Price data must contain {PRICE_COLUMN}.")
    
    reference = pd.to_numeric(data[PRICE_COLUMN], errors="raise").reindex(index).astype(float)
    if not np.isfinite(reference.to_numpy()).all():
        raise ValueError("Realized prices must be finite and cover every requested hour.")
    gross = to_gross_EUR_per_kWh(reference, surcharge_EUR_per_kWh, vat_rate) if price_basis == "net" else reference

    rng = np.random.default_rng(seed)
    values = np.repeat(gross.to_numpy()[:, None], n_scenarios, axis=1)
    unknown = index >= published_until(origin)
    shape = (int(unknown.sum()), n_scenarios)
    noise = rng.normal(0.0, mae_EUR_per_kWh * sqrt(pi / 2), size=shape)
    jumps = rng.random(shape) < jump_probability
    directions = rng.choice((-1.0, 1.0), size=shape)
    values[unknown] += noise + jumps * directions * jump_size_EUR_per_kWh

    # A separate seeded stream keeps the mean independent of scenario count.
    if forecast_mean_mae_EUR_per_kWh > 0:
        mean_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        mean_noise = mean_rng.normal(
            0.0, forecast_mean_mae_EUR_per_kWh * sqrt(pi / 2), size=shape[0]
        )
        values[unknown] += mean_noise[:, None]

    negative_count = int((values < 0).sum())
    if negative_count and negative_price_policy == "reject":
        raise ValueError(f"{negative_count} simulated gross prices are negative.")
    if negative_count:
        LOG.warning("Floored %s negative simulated gross prices to zero.", negative_count)
        values = np.maximum(values, 0.0)

    names = [f"scenario_{i:03d}" for i in range(n_scenarios)]
    return (
        pd.DataFrame(values, index=index, columns=names),
        pd.DataFrame({"scenario": names, "probability": np.full(n_scenarios, 1 / n_scenarios)}),
    )
