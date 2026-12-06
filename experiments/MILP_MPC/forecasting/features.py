"""Create leakage-safe long-table features for D+2 and D+3 price forecasts."""

from datetime import date, datetime, time, timedelta

import holidays
import numpy as np
import pandas as pd

from . import LOCAL_TZ


GERMANY_CODE = "DE"
REGION_CODE = "NW"
PRICE = "price_EUR_per_MWh"
PRICE_SUFFIX = "_price_EUR_per_MWh"
LAG_HOURS = (48, 72, 168)
PEAK_HOURS = np.arange(8, 20)  # Assumed peak split; not confirmed.
REGIONS = ("brandenburg", "schleswig", "bavaria", "bawue")
TEMPERATURE_COLUMNS = tuple(f"temperature_2m_{region}_forecast" for region in REGIONS)
GENERATION_COLUMNS = (
    "wind_onshore_MW",
    "wind_offshore_MW",
    "solar_MW",
    "residual_load_MW",
    "total_consumption_MW",
)


def get_local_origin(day: date) -> pd.Timestamp:
    """Build the assumed day-ahead publication timestamp for a local date.

    Args:
        day: Forecast-origin calendar date, interpreted in Europe/Berlin.

    Returns:
        Timezone-aware timestamp at 13:00 Europe/Berlin.
    """
    return pd.Timestamp(datetime.combine(day, time(13)), tz=LOCAL_TZ)


def _local_day_hours(day: date) -> pd.DatetimeIndex:
    """Return UTC hours of a Europe/Berlin calendar day, including DST changes."""
    start = pd.Timestamp(datetime.combine(day, time(0)), tz=LOCAL_TZ).tz_convert("UTC")
    end = pd.Timestamp(
        datetime.combine(day + timedelta(days=1), time(0)), tz=LOCAL_TZ
    ).tz_convert("UTC")
    return pd.date_range(start, end, freq="h", inclusive="left")


def _hourly_curve(prices: pd.Series, local_index: pd.DatetimeIndex) -> pd.Series:
    """Average a published day into 24 local-hour values, filling missing DST hours."""
    hourly = prices.groupby(local_index.hour).mean()
    return hourly.reindex(range(24)).interpolate(limit_direction="both")


def _curve_features(curve: pd.Series, hours: np.ndarray, prefix: str) -> dict:
    """Return same-hour and daily summary values for a 24-hour price curve."""
    values = curve.to_numpy()
    peak = np.isin(np.arange(24), PEAK_HOURS)
    return {
        f"{prefix}_same_hour": values[hours],
        f"{prefix}_daily_mean": values.mean(),
        f"{prefix}_daily_min": values.min(),
        f"{prefix}_daily_max": values.max(),
        f"{prefix}_peak_mean": values[peak].mean(),
        f"{prefix}_offpeak_mean": values[~peak].mean(),
    }


def make_features(data: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Build D+2 and D+3 feature rows for one 13:00 Europe/Berlin origin.

    Args:
        data: Hourly UTC-indexed prices and predictors. Only data published or
            observed by the origin may influence the features.
        origin: Timezone-aware forecast origin at 13:00 Europe/Berlin.

    Returns:
        One row per target UTC hour for D+2 and D+3, with an `origin` column.
        The D+1 naive baseline is `d1_same_hour` for the DE price.
    """
    origin = origin.tz_convert("UTC")
    local_origin = origin.tz_convert(LOCAL_TZ)
    if local_origin.hour != 13 or local_origin.minute or local_origin.second:
        raise ValueError("Forecast origin must be 13:00 Europe/Berlin")
    if origin not in data.index:
        raise ValueError(f"Missing predictor observations at {origin}")

    # Collect the day-ahead prices published at the origin for D+1.
    next_day = local_origin.date() + timedelta(days=1)
    local_index = pd.DatetimeIndex(data.index).tz_convert(LOCAL_TZ)
    published = data.loc[local_index.date == next_day]
    if len(published) not in (23, 24, 25):
        raise ValueError(f"Missing published day-ahead prices for {next_day}")
    published_local = pd.DatetimeIndex(published.index).tz_convert(LOCAL_TZ)
    published_end = published.index.max()

    neighbour_columns = [col for col in data.columns if col.endswith(PRICE_SUFFIX)]
    if not neighbour_columns:
        raise ValueError("No neighbouring price columns found in data")
    curves = {
        col: _hourly_curve(published[col], published_local)
        for col in [PRICE, *neighbour_columns]
    }

    # Target rows cover the full local D+2 and D+3 days.
    targets = _local_day_hours(local_origin.date() + timedelta(days=2)).append(
        _local_day_hours(local_origin.date() + timedelta(days=3))
    )
    local_targets = targets.tz_convert(LOCAL_TZ)
    hours = local_targets.hour.to_numpy()

    # Lagged prices must already be published at the origin. Lags are whole local
    # calendar days, so the same clock hour is used across DST changes.
    values = {}
    local_naive = pd.DatetimeIndex(local_targets.tz_localize(None))
    for lag in LAG_HOURS:
        if lag % 24:
            raise ValueError(f"Lag {lag}h must be a whole number of days")
        lag_times = (
            local_naive - pd.Timedelta(days=lag // 24)
        ).tz_localize(LOCAL_TZ, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
        lag_values = data[PRICE].reindex(lag_times)
        if lag_times.max() > published_end or lag_values.isna().any():
            raise ValueError(f"Price lag {lag}h is not known at {origin}")
        values[f"price_lag_{lag}h"] = lag_values.to_numpy()

    values.update(_curve_features(curves[PRICE], hours, "d1"))
    neighbour_mean = pd.DataFrame({col: curves[col] for col in neighbour_columns}).mean(axis=1)
    values.update(_curve_features(neighbour_mean, hours, "nb_d1"))
    for col in neighbour_columns:
        country = col.removesuffix(PRICE_SUFFIX)
        values[f"d1_{country}_same_hour"] = curves[col].to_numpy()[hours]

    # Forecast weather is averaged for temperature and kept per region otherwise.
    forecast_columns = [col for col in data.columns if col.endswith("_forecast")]
    forecast = data.reindex(targets)[forecast_columns]
    if forecast.isna().any().any():
        raise ValueError(f"Missing forecast weather for {origin}")
    values["temperature_2m_mean_forecast"] = (
        forecast[list(TEMPERATURE_COLUMNS)].mean(axis=1).to_numpy()
    )
    for col in forecast_columns:
        if col not in TEMPERATURE_COLUMNS:
            values[col] = forecast[col].to_numpy()

    # Realised generation is known only up to the last completed hour before origin.
    previous = origin - pd.Timedelta(hours=1)
    recent = data.loc[previous - pd.Timedelta(hours=23) : previous, list(GENERATION_COLUMNS)]
    if len(recent) != 24:
        raise ValueError(f"Missing 24-hour generation history at {origin}")
    for col in GENERATION_COLUMNS:
        values[f"observed_{col}"] = data.loc[previous, col]
        values[f"mean_24h_{col}"] = recent[col].mean()

    german_holidays = holidays.country_holidays(
        GERMANY_CODE, subdiv=REGION_CODE, years=sorted(set(local_targets.year))
    )
    values.update(
        {
            "hour": hours,
            "day_of_week": local_targets.dayofweek.to_numpy(),
            "month": local_targets.month.to_numpy(),
            "is_weekend": (local_targets.dayofweek >= 5).astype(int),
            "is_holiday": [int(day in german_holidays) for day in local_targets.date],
            "lead_hrs": ((targets - origin) / pd.Timedelta(hours=1)).to_numpy(),
        }
    )

    features = pd.DataFrame(values, index=targets)
    features["origin"] = origin.isoformat()
    return features


def training_features(
    data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Stack D+2 and D+3 rows for every origin whose targets lie in the period.

    Args:
        data: Hourly UTC-indexed prices and predictors.
        start: Inclusive, timezone-aware UTC start of the target period.
        end: Inclusive, timezone-aware UTC end of the target period.

    Returns:
        Long-table feature rows indexed by UTC target hour. A target hour appears
        once per origin, distinguished by the `origin` column and `lead_hrs`.
    """
    first_day = start.tz_convert(LOCAL_TZ).date()
    last_day = end.tz_convert(LOCAL_TZ).date()
    max_lag = pd.Timedelta(hours=max(LAG_HOURS))
    parts = []

    for offset in range((last_day - first_day).days + 4):
        day = first_day - timedelta(days=3) + timedelta(days=offset)
        targets_first = _local_day_hours(day + timedelta(days=2))[0]
        targets_last = _local_day_hours(day + timedelta(days=3))[-1]
        if targets_first < start or targets_last > end:
            continue
        if targets_first - max_lag < data.index[0]:
            continue
        parts.append(make_features(data, get_local_origin(day)))

    if not parts:
        raise ValueError("Insufficient data to construct training features")
    return pd.concat(parts).sort_index(kind="stable")
