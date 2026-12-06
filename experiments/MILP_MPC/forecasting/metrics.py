"""Shared electricity-price conversions and error metrics."""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import overload

import numpy as np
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


def to_gross_EUR_per_MWh(
    net_prices_EUR_per_MWh: pd.Series,
    surcharge_EUR_per_kWh: float,
    vat_rate: float,
) -> pd.Series:
    """Convert net EUR/MWh prices to gross EUR/MWh, rounded half-up to cents."""
    surcharge_EUR_per_MWh = Decimal(str(surcharge_EUR_per_kWh)) * 1000
    vat_multiplier = Decimal(1) + Decimal(str(vat_rate))

    def convert(net_price: float) -> float:
        try:
            net = Decimal(str(net_price))
        except InvalidOperation as error:
            raise ValueError(f"Invalid net price: {net_price!r}") from error
        if not net.is_finite():
            return float(net)

        subtotal = net + surcharge_EUR_per_MWh
        gross = subtotal * vat_multiplier if subtotal > 0 else subtotal
        return float(
            gross.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )

    return net_prices_EUR_per_MWh.map(convert)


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


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the weighted mean of each row of a (hours, scenarios) array."""
    return values @ _normalized(weights)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """Return the weighted q-quantile of each row of a (hours, scenarios) array.

    Uses the lower quantile: the smallest value whose cumulative weight reaches q.
    """
    if not 0 < q < 1:
        raise ValueError("Quantile must be strictly between zero and one")
    normalized = _normalized(weights)
    order = np.argsort(values, axis=1)
    sorted_values = np.take_along_axis(values, order, axis=1)
    cumulative = np.cumsum(normalized[order], axis=1)
    index = np.argmax(cumulative >= q - 1e-12, axis=1)
    return sorted_values[np.arange(len(values)), index]


def _normalized(weights: np.ndarray) -> np.ndarray:
    """Return nonnegative weights scaled to sum to one."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be a one-dimensional nonnegative finite array")
    total = weights.sum()
    if total <= 0:
        raise ValueError("Weights must have a positive sum")
    return weights / total
