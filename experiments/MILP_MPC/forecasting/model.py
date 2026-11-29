"""Fit and evaluate chronological skforecast price models."""

import itertools
import random
from datetime import date, timedelta

import pandas as pd
from skforecast.recursive import ForecasterRecursive
from xgboost import XGBRegressor

from . import LOCAL_TZ
from .metrics import mean_absolute_error_EUR_per_MWh, to_gross_EUR_per_kWh
from forecasting.features import get_local_origin, make_features


def fit_model(
    data: pd.DataFrame, features: pd.DataFrame, end: pd.Timestamp, params: dict
) -> ForecasterRecursive:
    """Fit a recursive XGBoost forecaster using data through the cutoff."""
    exog = features.loc[:end]

    forecaster = ForecasterRecursive(
        estimator=XGBRegressor(
            **params, objective="reg:squarederror", n_jobs=1, random_state=42
        ),
        lags=[1, 24, 48, 72, 168],
    )
    forecaster.fit(
        y=data.loc[exog.index, "price_EUR_per_MWh"],
        exog=exog,
        store_in_sample_residuals=False,
    )
    return forecaster


def get_forecast_inputs(
    data: pd.DataFrame, origin: pd.Timestamp, window_size: int
) -> tuple[pd.Series, pd.DataFrame]:
    """Return the published price history and D+2/D+3 exogenous inputs."""

    local_origin = origin.tz_convert(LOCAL_TZ)

    start_day = local_origin.date() + timedelta(days=2)
    end_day = local_origin.date() + timedelta(days=4)
    start = pd.Timestamp(start_day, tz=LOCAL_TZ).tz_convert("UTC")
    end = pd.Timestamp(end_day, tz=LOCAL_TZ).tz_convert("UTC")

    targets = pd.date_range(start, end, freq="h", inclusive="left")
    history_end = start - pd.Timedelta(hours=1)
    history = data.loc[:history_end, "price_EUR_per_MWh"].tail(window_size)

    if len(history) != window_size or history.index[-1] != history_end:
        raise ValueError(f"Insufficient published price history for {origin}")

    return history, make_features(data, targets, origin)


def evaluate(
    forecaster: ForecasterRecursive,
    data: pd.DataFrame,
    start: date,
    end: date,
    stride_days: int,
    surcharge_EUR_per_kWh: float,
    vat_rate: float,
    n_boot: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Backtest at daily origins and score gross prices in EUR/MWh.

    Args:
        forecaster: Fitted recursive forecaster.
        data: Historical net prices and predictors indexed by UTC timestamps.
        start: First Europe/Berlin forecast-origin date to evaluate.
        end: Last date in the validation period, inclusive.
        stride_days: Days between consecutive forecast origins.
        surcharge_EUR_per_kWh: Fixed tariff surcharge.
        vat_rate: VAT rate applied to positive price subtotals.
        n_boot: Optional number of bootstrap trajectories for coverage metrics.

    Returns:
        Forecast rows indexed by UTC target timestamps and summary metrics.
        Price conversion does not change timestamps or their timezone.
    """
    records = []
    actual_correlations = []
    scenario_correlations = []

    for day in pd.date_range(start, end - timedelta(days=3), freq=f"{stride_days}D"):
        origin = get_local_origin(day.date())
        history, exog = get_forecast_inputs(data, origin, forecaster.window_size)
        actual_net_EUR_per_MWh = data["price_EUR_per_MWh"].reindex(exog.index)
        if actual_net_EUR_per_MWh.isna().any():
            raise ValueError(f"Missing evaluation prices for {origin}")
        prediction_net_EUR_per_MWh = forecaster.predict(
            steps=len(exog), last_window=history, exog=exog
        )
        actual_gross_EUR_per_MWh = to_gross_EUR_per_kWh(
            actual_net_EUR_per_MWh, surcharge_EUR_per_kWh, vat_rate
        ) * 1000
        prediction_gross_EUR_per_MWh = to_gross_EUR_per_kWh(
            prediction_net_EUR_per_MWh, surcharge_EUR_per_kWh, vat_rate
        ) * 1000

        frame = pd.DataFrame(
            {
                "origin": origin.isoformat(),
                "actual_net_EUR_per_MWh": actual_net_EUR_per_MWh,
                "prediction_net_EUR_per_MWh": prediction_net_EUR_per_MWh,
                "actual_gross_EUR_per_MWh": actual_gross_EUR_per_MWh,
                "prediction_gross_EUR_per_MWh": prediction_gross_EUR_per_MWh,
                "day_ahead": [
                    (target.date() - origin.date()).days
                    for target in pd.DatetimeIndex(exog.index).tz_convert(
                        LOCAL_TZ
                    )
                ],
            }
        )

        # Optional recursive bootstrap paths support coverage and dependence checks.
        if n_boot:
            paths = forecaster.predict_bootstrapping(
                steps=len(exog),
                last_window=history,
                exog=exog,
                n_boot=n_boot,
                use_in_sample_residuals=False,
                use_binned_residuals=False,
                random_state=day.date().toordinal(),
            )
            paths_gross_EUR_per_MWh = to_gross_EUR_per_kWh(
                paths, surcharge_EUR_per_kWh, vat_rate
            ) * 1000
            frame["lower_80_EUR_per_MWh"] = paths_gross_EUR_per_MWh.quantile(
                0.1, axis=1
            )
            frame["upper_80_EUR_per_MWh"] = paths_gross_EUR_per_MWh.quantile(
                0.9, axis=1
            )
            actual_correlations.append(
                (actual_net_EUR_per_MWh - prediction_net_EUR_per_MWh).autocorr()
            )
            residual_paths = paths.subtract(prediction_net_EUR_per_MWh, axis=0)
            scenario_correlations.extend(
                residual_paths[column].autocorr() for column in residual_paths.columns
            )

        records.append(frame)

    if not records:
        raise ValueError("Validation period has no complete D+2/D+3 forecast origins")
    result = pd.concat(records).rename_axis("timestamp")

    metrics = {
        "mae_EUR_per_MWh": mean_absolute_error_EUR_per_MWh(
            result["actual_gross_EUR_per_MWh"],
            result["prediction_gross_EUR_per_MWh"],
        ),
        "mae_d2_EUR_per_MWh": mean_absolute_error_EUR_per_MWh(
            result.loc[result["day_ahead"] == 2, "actual_gross_EUR_per_MWh"],
            result.loc[result["day_ahead"] == 2, "prediction_gross_EUR_per_MWh"],
        ),
        "mae_d3_EUR_per_MWh": mean_absolute_error_EUR_per_MWh(
            result.loc[result["day_ahead"] == 3, "actual_gross_EUR_per_MWh"],
            result.loc[result["day_ahead"] == 3, "prediction_gross_EUR_per_MWh"],
        ),
        "n_origins": len(records),
        "n_hours": len(result),
    }

    if n_boot:
        metrics["nominal_80_coverage"] = float(
            (
                (result["actual_gross_EUR_per_MWh"] >= result["lower_80_EUR_per_MWh"])
                & (result["actual_gross_EUR_per_MWh"] <= result["upper_80_EUR_per_MWh"])
            ).mean()
        )
        observed = pd.Series(actual_correlations).dropna()
        simulated = pd.Series(scenario_correlations).dropna()
        metrics["mean_actual_error_lag1_correlation"] = (
            float(observed.mean()) if not observed.empty else None
        )
        metrics["mean_scenario_error_lag1_correlation"] = (
            float(simulated.mean()) if not simulated.empty else None
        )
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


def set_calibration(forecaster: ForecasterRecursive, residual_data: pd.DataFrame) -> None:
    """Store chronological out-of-sample errors for bootstrapping."""
    forecaster.set_out_sample_residuals(
        y_true=residual_data["actual_net_EUR_per_MWh"].to_numpy(dtype=float),
        y_pred=residual_data["prediction_net_EUR_per_MWh"].to_numpy(dtype=float),
    )
