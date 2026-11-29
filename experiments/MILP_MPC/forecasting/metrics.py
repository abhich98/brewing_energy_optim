"""Shared electricity-price conversions and error metrics."""

from typing import overload

import pandas as pd


@overload
def to_gross_EUR_per_kWh(
    net_prices_EUR_per_MWh: pd.Series,
    surcharge_EUR_per_kWh: float,
    vat_rate: float,
) -> pd.Series: ...


@overload
def to_gross_EUR_per_kWh(
    net_prices_EUR_per_MWh: pd.DataFrame,
    surcharge_EUR_per_kWh: float,
    vat_rate: float,
) -> pd.DataFrame: ...


def to_gross_EUR_per_kWh(
    net_prices_EUR_per_MWh: pd.Series | pd.DataFrame,
    surcharge_EUR_per_kWh: float,
    vat_rate: float,
) -> pd.Series | pd.DataFrame:
    """Convert net EUR/MWh prices to gross EUR/kWh using the configured tariff."""
    if isinstance(net_prices_EUR_per_MWh, pd.DataFrame):
        subtotal_EUR_per_kWh = net_prices_EUR_per_MWh / 1000 + surcharge_EUR_per_kWh
        return subtotal_EUR_per_kWh.where(
            subtotal_EUR_per_kWh <= 0,
            subtotal_EUR_per_kWh * (1 + vat_rate),
        )

    subtotal_EUR_per_kWh = net_prices_EUR_per_MWh / 1000 + surcharge_EUR_per_kWh
    return subtotal_EUR_per_kWh.where(
        subtotal_EUR_per_kWh <= 0,
        subtotal_EUR_per_kWh * (1 + vat_rate),
    )


def mean_absolute_error_EUR_per_MWh(
    actual_EUR_per_MWh: pd.Series,
    predicted_EUR_per_MWh: pd.Series,
) -> float:
    """Calculate EUR/MWh MAE for aligned actual and predicted prices.

    Timestamp indexes, including their timezones, must match; no conversion occurs.
    """
    if not actual_EUR_per_MWh.index.equals(predicted_EUR_per_MWh.index):
        raise ValueError("Actual and predicted price timestamps must match")
    if actual_EUR_per_MWh.empty:
        raise ValueError("Cannot calculate MAE for empty price series")
    return float((actual_EUR_per_MWh - predicted_EUR_per_MWh).abs().mean())
