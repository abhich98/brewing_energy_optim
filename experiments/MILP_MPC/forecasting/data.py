"""Load the DVC-managed hourly price and predictor datasets."""

from calendar import week
from pathlib import Path

import numpy as np
import pandas as pd

from . import YEARS, LOCAL_TZ


def _column_name_with_SI_units(column: str) -> str:
    """Normalize external lowercase price and power units to project naming."""
    if column == "price_eur_mwh":
        return "price_EUR_per_MWh"
    if column.endswith("_price_eur_mwh"):
        return f"{column.removesuffix('_price_eur_mwh')}_price_EUR_per_MWh"
    if column.endswith("_mw"):
        return f"{column.removesuffix('_mw')}_MW"
    return column


def load_data(data_dir: Path) -> pd.DataFrame:
    """Load aligned CSV pairs into a continuous UTC-indexed dataframe."""
    frames = []

    # Pair each year's prices and predictors on their Berlin-local timestamps.
    for year in YEARS:
        pair = []

        for name in (
            f"day_ahead_prices_{year}_without_taxes.csv",
            f"weather_misc_data_{year}.csv",
        ):
            frame = pd.read_csv(data_dir / name)
            frame = frame.rename(
                columns={
                    column: _column_name_with_SI_units(column)
                    for column in frame.columns
                }
            )
            index = pd.DatetimeIndex(pd.to_datetime(frame.pop("datetime")))
            frame.index = index.tz_localize(
                LOCAL_TZ, ambiguous="infer", nonexistent="raise"
            ).tz_convert("UTC")
            if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
                raise ValueError(f"{name} has invalid or duplicate timestamps")
            pair.append(frame)

        if not pair[0].index.equals(pair[1].index):
            raise ValueError(f"Price and predictor timestamps differ in {year}")
        frames.append(pd.concat(pair, axis=1))

    data = pd.concat(frames)


    # Filling gaps in weather forecast data with data from previous weeks
    forecast_columns = [col for col in data.columns if col.endswith("_forecast")]
    for col in forecast_columns:
        index_na = data.index[data[col].isna()]
        data.loc[index_na, col] = data.loc[index_na - pd.Timedelta(weeks=1), col].values

    # Check if any data is still missing after filling gaps from previous weeks
    if data.isna().any().any():
        raise ValueError("Forecast inputs contain missing values")
    data = data.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Forecast inputs contain non-finite values")
    expected = pd.date_range(data.index[0], data.index[-1], freq="h")
    if not data.index.equals(expected):
        raise ValueError("Forecast inputs do not form a continuous hourly series")

    return data.asfreq("h")
