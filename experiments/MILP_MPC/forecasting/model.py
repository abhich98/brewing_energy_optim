"""Fit and evaluate direct XGBoost day-ahead price models."""

import itertools
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .features import PRICE, get_local_origin, make_features
from .metrics import mean_absolute_error_EUR_per_MWh, to_gross_EUR_per_kWh
from . import LOCAL_TZ


class PriceModel:
    """Direct XGBoost regressor with optional out-of-sample residuals."""

    def __init__(self, regressor: XGBRegressor, feature_columns: list[str]) -> None:
        self.regressor = regressor
        self.feature_columns = feature_columns
        self.residuals: np.ndarray | None = None
        self.residual_paths: pd.DataFrame | None = None

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return net EUR/MWh predictions for long-table feature rows."""
        return self.regressor.predict(features[self.feature_columns])


def fit_model(
    data: pd.DataFrame, features: pd.DataFrame, cutoff: pd.Timestamp, params: dict
) -> PriceModel:
    """Fit on net prices for target hours at or before the cutoff."""
    train = features.loc[features.index <= cutoff]
    if train.empty:
        raise ValueError("No training rows at or before the cutoff")
    feature_columns = [column for column in features.columns if column != "origin"]
    target = data[PRICE].reindex(train.index).to_numpy(dtype=float)
    if np.isnan(target).any():
        raise ValueError("Missing training prices")

    regressor = XGBRegressor(
        **params, objective="reg:absoluteerror", n_jobs=1, random_state=42
    )
    regressor.fit(train[feature_columns], target)
    return PriceModel(regressor, feature_columns)


def _mae(result: pd.DataFrame, column: str, lead_day: int | None = None) -> float:
    """Return gross MAE in EUR/MWh for all rows or one lead day."""
    rows = result if lead_day is None else result[result["lead_day"] == lead_day]
    return mean_absolute_error_EUR_per_MWh(
        rows["actual_gross_EUR_per_MWh"], rows[f"{column}_gross_EUR_per_MWh"]
    )


def evaluate(
    model: PriceModel,
    data: pd.DataFrame,
    start: date,
    end: date,
    stride_days: int,
    surcharge_EUR_per_kWh: float,
    vat_rate: float,
) -> tuple[pd.DataFrame, dict]:
    """Backtest D+2/D+3 forecasts and the D+1 naive baseline in gross EUR/MWh.

    Args:
        model: Fitted price model. If calibrated, 80% residual bands and coverage
            are reported.
        data: Historical net prices and predictors indexed by UTC timestamps.
        start: First Europe/Berlin forecast-origin date to evaluate.
        end: Last date in the validation period, inclusive.
        stride_days: Days between consecutive forecast origins.
        surcharge_EUR_per_kWh: Fixed tariff surcharge.
        vat_rate: VAT rate applied to positive price subtotals.

    Returns:
        Forecast rows indexed by UTC target timestamps, and summary metrics.
        The naive baseline uses the published D+1 price at the same clock hour.
    """
    frames = []
    autocorrelations = []

    for day in pd.date_range(start, end - timedelta(days=3), freq=f"{stride_days}D"):
        origin = get_local_origin(day.date())
        features = make_features(data, origin)
        actual_net = data[PRICE].reindex(features.index)
        if actual_net.isna().any():
            raise ValueError(f"Missing evaluation prices for {origin}")

        prediction_net = pd.Series(model.predict(features), index=features.index)
        naive_net = pd.Series(features["d1_same_hour"].to_numpy(), index=features.index)
        frame = pd.DataFrame(
            {
                "origin": origin.isoformat(),
                "lead_day": [
                    (target.date() - origin.date()).days
                    for target in features.index.tz_convert(LOCAL_TZ)
                ],
                "actual_net_EUR_per_MWh": actual_net,
                "prediction_net_EUR_per_MWh": prediction_net,
                "naive_net_EUR_per_MWh": naive_net,
            },
            index=features.index,
        )

        for name in ("actual", "prediction", "naive"):
            frame[f"{name}_gross_EUR_per_MWh"] = to_gross_EUR_per_kWh(
                frame[f"{name}_net_EUR_per_MWh"], surcharge_EUR_per_kWh, vat_rate
            ) * 1000

        if model.residuals is not None:
            low, high = np.quantile(model.residuals, [0.1, 0.9])
            frame["lower_80_EUR_per_MWh"] = to_gross_EUR_per_kWh(
                prediction_net + low, surcharge_EUR_per_kWh, vat_rate
            ) * 1000
            frame["upper_80_EUR_per_MWh"] = to_gross_EUR_per_kWh(
                prediction_net + high, surcharge_EUR_per_kWh, vat_rate
            ) * 1000

        # Lag-1 autocorrelation of errors within each D+2 and D+3 day.
        errors = actual_net - prediction_net
        for lead_day in (2, 3):
            day_errors = errors[frame["lead_day"].to_numpy() == lead_day]
            autocorrelations.append(day_errors.autocorr())

        frames.append(frame)

    if not frames:
        raise ValueError("Validation period has no complete D+2/D+3 forecast origins")
    result = pd.concat(frames).rename_axis("timestamp")

    metrics = {
        "mae_EUR_per_MWh": _mae(result, "prediction"),
        "mae_d2_EUR_per_MWh": _mae(result, "prediction", 2),
        "mae_d3_EUR_per_MWh": _mae(result, "prediction", 3),
        "naive_d1_mae_EUR_per_MWh": _mae(result, "naive"),
        "naive_d1_mae_d2_EUR_per_MWh": _mae(result, "naive", 2),
        "naive_d1_mae_d3_EUR_per_MWh": _mae(result, "naive", 3),
        "mean_error_lag1_autocorrelation": float(
            pd.Series(autocorrelations).dropna().mean()
        ),
        "n_origins": len(frames),
        "n_hours": len(result),
    }

    if "lower_80_EUR_per_MWh" in result:
        covered = result["actual_gross_EUR_per_MWh"].between(
            result["lower_80_EUR_per_MWh"], result["upper_80_EUR_per_MWh"]
        )
        metrics["nominal_80_coverage"] = float(covered.mean())
    return result, metrics


def candidate_parameters(config: dict) -> list[dict]:
    """Sample a reproducible, bounded set of XGBoost configurations."""
    grid = config["parameter_grid"]
    keys = list(grid)
    combinations = [
        dict(zip(keys, values)) for values in itertools.product(*grid.values())
    ]
    count = min(config["tuning_candidates"], len(combinations))
    return random.Random(config["seed"]).sample(combinations, count)


def residual_keys(timestamps: pd.DatetimeIndex, origin: pd.Timestamp) -> list[tuple[int, int]]:
    """Return (lead day, Berlin clock hour) keys aligning targets with error paths."""
    origin_date = origin.tz_convert(LOCAL_TZ).date()
    return [
        ((target.date() - origin_date).days, target.hour)
        for target in timestamps.tz_convert(LOCAL_TZ)
    ]


def set_calibration(model: PriceModel, residual_data: pd.DataFrame) -> None:
    """Store out-of-sample net-price errors as flat bands and per-origin day paths."""
    errors = (
        residual_data["actual_net_EUR_per_MWh"]
        - residual_data["prediction_net_EUR_per_MWh"]
    ).to_numpy(dtype=float)
    model.residuals = errors

    # Average duplicate clock hours on DST days; fill gaps with the mean error.
    local_hours = pd.DatetimeIndex(residual_data.index).tz_convert(LOCAL_TZ).hour.to_numpy()
    paths = (
        pd.Series(errors)
        .groupby(
            [
                residual_data["origin"].to_numpy(),
                residual_data["lead_day"].to_numpy(),
                local_hours,
            ]
        )
        .mean()
        .unstack(level=[1, 2])
    )
    full_columns = pd.MultiIndex.from_product([[2, 3], range(24)])
    paths = paths.reindex(columns=full_columns)
    model.residual_paths = paths.fillna(paths.mean()).fillna(float(errors.mean()))
