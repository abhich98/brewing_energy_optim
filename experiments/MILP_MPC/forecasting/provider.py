"""Provide known and probabilistic gross electricity prices to MPC."""

from math import isfinite

import numpy as np
import pandas as pd
from skforecast.recursive import ForecasterRecursive

from forecasting.model import get_forecast_inputs
from . import LOCAL_TZ


def price_scenarios(
    forecaster: ForecasterRecursive,
    data: pd.DataFrame,
    origin: pd.Timestamp,
    n_scenarios: int,
    seed: int,
    surcharge_eur_kwh: float,
    vat: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate known and bootstrapped gross-price scenario trajectories.

    Args:
        forecaster: Fitted skforecast forecaster with out-of-sample residuals
            available for bootstrapping.
        data: Historical predictor and net-price data indexed by timezone-aware
            UTC timestamps.
        origin: Timezone-aware forecast timestamp. It is converted to UTC for
            data alignment and must represent 13:00 Europe/Berlin.
        n_scenarios: Positive number of equally weighted bootstrap trajectories.
        seed: Random seed used to reproduce the sampled scenarios.
        surcharge_eur_kwh: Nonnegative fixed surcharge added to net EUR/kWh.
        vat: Nonnegative VAT rate applied when the price subtotal is positive.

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
        or not isfinite(surcharge_eur_kwh)
        or not isfinite(vat)
        or surcharge_eur_kwh < 0
        or vat < 0
    ):
        raise ValueError("Scenario count must be positive and price rates nonnegative")

    history, exog = get_forecast_inputs(data, origin, forecaster.window_size)
    price_trajectories = forecaster.predict_bootstrapping(
        steps=len(exog),
        last_window=history,
        exog=exog,
        n_boot=n_scenarios,
        use_in_sample_residuals=False,
        use_binned_residuals=False,
        random_state=seed,
    )

    # Prepend published prices so every trajectory has the same known prefix.
    start = origin.tz_convert(LOCAL_TZ).tz_convert("UTC") 
    known = data.loc[start:exog.index[0] - pd.Timedelta(hours=1), "price_eur_mwh"]
    expected = pd.date_range(start, exog.index[0], freq="h", inclusive="left")
    if not known.index.equals(expected):
        raise ValueError("Published prices do not cover the known part of the horizon")

    known_price_trajectories = pd.DataFrame(
        np.repeat(known.to_numpy()[:, None], n_scenarios, axis=1),
        index=known.index,
        columns=price_trajectories.columns,
    )
    net = pd.concat([known_price_trajectories, price_trajectories])

    # Convert net EUR/MWh to gross EUR/kWh using the configured VAT rule.
    subtotal = net / 1000 + surcharge_eur_kwh
    gross = subtotal.where(subtotal <= 0, subtotal * (1 + vat))
    gross.columns = [f"scenario_{i:03d}" for i in range(n_scenarios)]
    probabilities = pd.DataFrame(
        {
            "scenario": gross.columns,
            "probability": np.full(n_scenarios, 1 / n_scenarios),
        }
    )
    return gross, probabilities
