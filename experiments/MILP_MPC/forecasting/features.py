"""Create forecast-time-safe calendar and historical predictor features."""

from datetime import date, datetime, time, timedelta

import holidays
import pandas as pd

from . import LOCAL_TZ


GERMANY_CODE = "DE"
REGION_CODE = "NW"


def get_local_origin(day: date) -> pd.Timestamp:
    """Build the assumed day-ahead publication timestamp for a local date.

    Args:
        day: Forecast-origin calendar date, interpreted in Europe/Berlin.

    Returns:
        Timezone-aware timestamp at 13:00 Europe/Berlin.
    """
    return pd.Timestamp(datetime.combine(day, time(13)), tz=LOCAL_TZ)


def make_features(
    data: pd.DataFrame, targets: pd.DatetimeIndex, origin: pd.Timestamp
) -> pd.DataFrame:
    """Build leakage-safe features for target timestamps.

    Args:
        data: Historical predictor and price data indexed by timezone-aware UTC
            timestamps. The origin row and published D+1 prices must be present.
        targets: Timezone-aware UTC timestamps for the forecast targets.
        origin: Timezone-aware forecast origin. It is converted to UTC for data
            lookup and must represent 13:00 Europe/Berlin.

    Returns:
        Feature rows indexed by the target UTC timestamps. Calendar features
        (`hour`, `day_of_week`, `month`, `is_weekend`, and `is_holiday`) use
        Europe/Berlin local time.
    """
    origin = origin.tz_convert("UTC")

    # Validate the forecast cutoff and collect the published next-day prices.
    if origin not in data.index:
        raise ValueError(f"Missing predictor observations at {origin}")
    local_origin = origin.tz_convert(LOCAL_TZ)
    if local_origin.hour != 13 or local_origin.minute or local_origin.second:
        raise ValueError("Forecast origin must be 13:00 Europe/Berlin")

    next_day = local_origin.date() + timedelta(days=1)
    local_index = pd.DatetimeIndex(data.index).tz_convert(LOCAL_TZ)
    published = data.loc[local_index.date == next_day, "price_EUR_per_MWh"]
    if len(published) not in (23, 24, 25):
        raise ValueError(f"Missing published day-ahead prices for {next_day}")

    # These transformations ensure that there are not duplicates, say because of daylight saving time, and no missing hours
    local_published_index = pd.DatetimeIndex(published.index).tz_convert(LOCAL_TZ)
    hourly = published.groupby(local_published_index.hour).mean()
    hourly = hourly.reindex(range(24)).interpolate(limit_direction="both")

    # Use only the latest observation and trailing 24 hours available at origin.
    observed = data.loc[[origin]].iloc[0].drop("price_EUR_per_MWh")
    recent = data.loc[:origin].tail(24).drop(columns="price_EUR_per_MWh")
    if len(recent) != 24:
        raise ValueError(f"Missing 24-hour predictor history at {origin}")

    values = {f"observed_{name}": value for name, value in observed.items()}
    values.update({f"mean_24h_{name}": value for name, value in recent.mean().items()})
    values.update(
        {
            f"day_ahead_{hour:02d}": value
            for hour, value in enumerate(hourly.to_numpy())
        }
    )

    # Derive calendar features in local time while retaining UTC target indices.
    local_targets = targets.tz_convert(LOCAL_TZ)
    german_holidays = holidays.country_holidays(GERMANY_CODE, subdiv=REGION_CODE, years=local_targets.year)
    features = pd.DataFrame(values, index=targets)
    features["hour"] = local_targets.hour
    features["day_of_week"] = local_targets.dayofweek
    features["month"] = local_targets.month
    features["is_weekend"] = (local_targets.dayofweek >= 5).astype(int)
    features["is_holiday"] = [
        int(day in german_holidays) for day in local_targets.date
    ]
    features["lead_hrs"] = (targets - origin).total_seconds() / 3600

    return features


def training_features(
    data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Create historical features based on daily forecast origins.

    Args:
        data: Historical predictor and price data indexed by timezone-aware UTC
            timestamps.
        start: Inclusive, timezone-aware UTC start of the target period.
        end: Inclusive, timezone-aware UTC end of the target period.

    Returns:
        Feature rows indexed by hourly UTC target timestamps. Historical
        forecast origins are reconstructed at 13:00 Europe/Berlin and alternate
        between D+2 and D+3 lead times.
    """
    targets = pd.DatetimeIndex(data.loc[start:end].index)
    days = sorted({stamp.date() for stamp in targets.tz_convert(LOCAL_TZ)})
    parts = []

    # Reconstruct a publication-time origin for each target day.
    for day in days:
        local_origin = get_local_origin(day - timedelta(days=2 + day.toordinal() % 2))
        day_targets = targets[targets.tz_convert(LOCAL_TZ).date == day]
        if local_origin.tz_convert("UTC") - pd.Timedelta(hours=23) < data.index[0]:
            continue
        parts.append(make_features(data, day_targets, local_origin))

    if not parts:
        raise ValueError("Insufficient data to construct training features")
    return pd.concat(parts).asfreq("h")
