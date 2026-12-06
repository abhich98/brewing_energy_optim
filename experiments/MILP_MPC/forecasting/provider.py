"""Provide known and probabilistic gross electricity prices to MPC."""

from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

from .features import PRICE, make_features
from .metrics import to_gross_EUR_per_kWh
from .model import PriceModel, residual_keys
from forecasting.scenario_reduction import apply_reduction


def price_scenarios(
    model: PriceModel,
    data: pd.DataFrame,
    origin: pd.Timestamp,
    n_scenarios: int,
    seed: int,
    surcharge_EUR_per_kWh: float,
    vat_rate: float,
    *,
    reduction: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate known and bootstrapped gross-price scenario trajectories.

    Args:
        model: Fitted direct price model calibrated with out-of-sample residuals.
        data: Historical predictor and net-price data indexed by timezone-aware
            UTC timestamps.
        origin: Timezone-aware forecast timestamp. It is converted to UTC for
            data alignment and must represent 13:00 Europe/Berlin.
        n_scenarios: Positive number of equally weighted bootstrap trajectories.
        seed: Random seed used to reproduce the sampled scenarios.
        surcharge_EUR_per_kWh: Nonnegative fixed surcharge added to net EUR/kWh.
        vat_rate: Nonnegative VAT rate applied when the price subtotal is positive.
        reduction: Optional scenario-reduction block; when enabled, the bootstrap
            trajectories are reduced to weighted representatives.

    Returns:
        A pair of dataframes: gross EUR/kWh trajectories indexed by hourly UTC
        timestamps, with one `scenario_NNN` column per price trajectory; and a probability
        table with `scenario` and `probability` columns. All trajectories share the
        published-price prefix from 13:00 Europe/Berlin through D+1.
    """
    if (
        not isinstance(n_scenarios, int)
        or isinstance(n_scenarios, bool)
        or n_scenarios < 1
        or not isfinite(surcharge_EUR_per_kWh)
        or not isfinite(vat_rate)
        or surcharge_EUR_per_kWh < 0
        or vat_rate < 0
    ):
        raise ValueError("Scenario count must be positive and price rates nonnegative")

    if model.residual_paths is None:
        raise ValueError("Model needs out-of-sample residual paths to generate scenarios")

    # Each scenario reuses one historical origin's errors across the whole D+2/D+3 horizon.
    features = make_features(data, origin)
    rng = np.random.default_rng(seed)
    columns = model.residual_paths.columns.get_indexer(
        pd.MultiIndex.from_tuples(residual_keys(pd.DatetimeIndex(features.index), origin))
    )
    if (columns < 0).any():
        raise ValueError("Residual paths do not cover the forecast horizon")
    origins = rng.integers(0, len(model.residual_paths), size=n_scenarios)
    draws = model.residual_paths.to_numpy()[np.ix_(origins, columns)].T
    price_trajectories = pd.DataFrame(
        model.predict(features)[:, None] + draws,
        index=features.index,
    )

    # Prepend published prices so every trajectory has the same known prefix.
    start = origin.tz_convert("UTC")
    known = data.loc[start : features.index[0] - pd.Timedelta(hours=1), PRICE]
    expected = pd.date_range(start, features.index[0], freq="h", inclusive="left")
    if not known.index.equals(expected):
        raise ValueError("Published prices do not cover the known part of the horizon")

    known_price_trajectories = pd.DataFrame(
        np.repeat(known.to_numpy()[:, None], n_scenarios, axis=1),
        index=known.index,
        columns=price_trajectories.columns,
    )
    net_prices_EUR_per_MWh = pd.concat([known_price_trajectories, price_trajectories])

    # Convert net EUR/MWh to gross EUR/kWh using the configured VAT rule.
    gross_prices_EUR_per_kWh = to_gross_EUR_per_kWh(
        net_prices_EUR_per_MWh, surcharge_EUR_per_kWh, vat_rate
    )
    gross_prices_EUR_per_kWh.columns = [
        f"scenario_{i:03d}" for i in range(n_scenarios)
    ]
    probabilities = pd.DataFrame(
        {
            "scenario": gross_prices_EUR_per_kWh.columns,
            "probability": np.full(n_scenarios, 1 / n_scenarios),
        }
    )
    return apply_reduction(gross_prices_EUR_per_kWh, probabilities, reduction, seed)
