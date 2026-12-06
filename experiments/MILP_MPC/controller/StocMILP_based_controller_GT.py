"""Closed-loop stochastic SCIP MPC with oracle-backed simulated price scenarios."""

from __future__ import annotations

from bisect import bisect_right
from datetime import timedelta
import json
from math import isfinite
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from eta_utility import get_logger
from eta_utility.eta_x.agents import RuleBased
from stable_baselines3.common.base_class import BasePolicy
from stable_baselines3.common.vec_env import VecEnv

from controller.MILP_based_controller_GT import (
    build_clock_hour_intervals,
    sample_temperature_breakpoints,
)
from controller.price_data import (
    load_episode_prices,
    load_hourly_prices,
    publish_realized_prices,
)
from cooling_model.milp import CoolingConfig
from cooling_model.stochastic_milp import StochasticCoolingConfig
from cooling_model.stochastic_milp_scip import SCIPStochasticCoolingOptimizer, validate_solver_settings
from forecasting import LOCAL_TZ
from forecasting.data import load_data
from forecasting.provider import price_scenarios as forecaster_price_scenarios
from forecasting.scenario_reduction import load_price_scenario_config, parse_price_scenario_config
from forecasting.simulator import price_scenarios, published_until

logger = get_logger().getChild(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_intermediate_target_temperature(
    initial_K: float,
    target_K: float,
    horizon_end_env_step: int,
    deadline_env_step: int,
    power: float = 4
) -> float:
    """Calculate the intermediate upper threshold using a power curve."""

    fraction = min(1.0, max(0.0, horizon_end_env_step / deadline_env_step))
    curve = initial_K + (1 - (1 - fraction) ** power) * (target_K - initial_K)
    return max(target_K, curve)


def validate_episode_clock(start: Any, env_steps: int, env_step_duration_s: float) -> None:
    """Reject episodes whose naive local clock cannot represent elapsed FMU time."""
    timestamps = pd.date_range(start, periods=env_steps + 1, freq=pd.Timedelta(seconds=env_step_duration_s))
    if timestamps.tz is not None:
        raise ValueError("FMU scenario timestamps must be naive local Europe/Berlin time.")

    localized = timestamps.tz_localize(LOCAL_TZ, ambiguous="NaT", nonexistent="NaT")
    if localized.isna().any() or not (
        localized[1:] - localized[:-1] == pd.Timedelta(seconds=env_step_duration_s)
    ).all():
        raise ValueError("FMU episodes crossing a daylight-saving transition are not supported.")


class StochasticCoolingController(RuleBased):
    """Plan SCIP cooling decisions and apply only shared first-stage actions.
    
    Environment steps are FMU samples; MPC intervals are clock-hour planning
    intervals within a solve, and solve IDs identify reoptimization runs.
    """

    def __init__(
        self,
        policy: type[BasePolicy],
        env: VecEnv,
        verbose: int = 1,
        *,
        cooling_milp: Mapping[str, Any],
        price_scenario_config: str | Mapping[str, Any],
        price_file: str,
        price_scenario_source: str = "oracle",
        price_forecast_training_run: str | None = None,

        interval_duration_s: float = 3600,
        # Retry suboptimal or failed solves after completed MPC intervals.
        reoptimization_after: int = 1,
        temperature_deviation_threshold_K: float = 0.2,
        target_temperature_offset_K: float = 1.0,
        intermediate_target_power: float = 4,
        reference_mode: bool = False,
        solver: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:

        # TODO: Remove this legacy options check once everything settles
        if "solution_acceptance_criteria" in kwargs:
            raise ValueError("solution_acceptance_criteria has been removed; remove it from the configuration.")
        legacy_options = {
            "relative_gap", "solver_time_limit_s", "solver_relative_gap",
            "save_solver_diagnostics", "use_heuristic_start",
        } & kwargs.keys()
        if legacy_options:
            raise ValueError(f"Move solver options into the solver dictionary: {sorted(legacy_options)}.")

        super().__init__(policy=policy, env=env, verbose=verbose, **kwargs)

        if env.num_envs != 1:
            raise ValueError("StochasticCoolingController requires exactly one environment.")
        if not isinstance(reference_mode, bool):
            raise ValueError("reference_mode must be a boolean.")
        self.reference_mode = reference_mode
        if solver is not None and not isinstance(solver, Mapping):
            raise ValueError("solver must be a dictionary of solver options.")
        self.solver_options: dict[str, Any] = {
            "time_limit_s": 60,
            "relative_gap": 0.05,
            "save_diagnostics": False,
            "use_heuristic_start": True,
        }
        if solver is not None:
            unknown_options = solver.keys() - self.solver_options.keys()
            if unknown_options:
                raise ValueError(f"Unknown solver options: {sorted(unknown_options)}.")
            self.solver_options.update(solver)

        time_limit_s = self.solver_options["time_limit_s"]
        if (
            not isfinite(interval_duration_s) or interval_duration_s <= 0
            or not isinstance(time_limit_s, (int, float)) or isinstance(time_limit_s, bool)
            or not isfinite(time_limit_s) or time_limit_s <= 0
        ):
            raise ValueError("Interval duration and solver time limit must be finite and positive.")
        if not np.isclose(interval_duration_s, 3600):
            raise ValueError("MPC intervals must use the configured clock-hour duration of 3600 seconds.")
        if (
            isinstance(reoptimization_after, bool)
            or not isinstance(reoptimization_after, int)
            or reoptimization_after < 1
        ):
            raise ValueError("reoptimization_after must be a positive number of whole MPC intervals.")
        if not all(isfinite(x) and x >= 0 for x in (temperature_deviation_threshold_K, target_temperature_offset_K)):
            raise ValueError("Temperature deviation and target temperature offset must be finite and nonnegative.")
        if (
            not isinstance(intermediate_target_power, (int, float))
            or isinstance(intermediate_target_power, bool)
            or not isfinite(intermediate_target_power)
            or intermediate_target_power <= 0
        ):
            raise ValueError("intermediate_target_power must be finite and positive.")
        validate_solver_settings(self.solver_options["relative_gap"])
        if not isinstance(self.solver_options["save_diagnostics"], bool):
            raise ValueError("save_diagnostics must be a boolean.")
        if not isinstance(self.solver_options["use_heuristic_start"], bool):
            raise ValueError("use_heuristic_start must be a boolean.")

        self.env_step_duration_s = float(env.get_attr("sampling_time")[0])
        if not isfinite(self.env_step_duration_s) or self.env_step_duration_s <= 0:
            raise ValueError("FMU sampling time must be finite and positive.")
        self.retry_after_mpc_intervals = reoptimization_after
        self.temperature_deviation_threshold_K = temperature_deviation_threshold_K
        self.target_temperature_offset_K = target_temperature_offset_K
        self.intermediate_target_power = intermediate_target_power
        # Cooling decisions per scenario from the last accepted solve, keyed by interval end env step.
        self._previous_plan: dict[int, list[int]] = {}
        self.optim_model_parameters = dict(cooling_milp)
        if isinstance(price_scenario_config, str):
            self.price_scenario_parameters = load_price_scenario_config(PROJECT_ROOT / price_scenario_config)
        else:
            self.price_scenario_parameters = parse_price_scenario_config(dict(price_scenario_config))

        self.breakpoint_resolution = float(self.optim_model_parameters.pop("max_temperature_breakpoints_res_K"))
        if not isfinite(self.breakpoint_resolution) or self.breakpoint_resolution <= 0:
            raise ValueError("Breakpoint resolution must be finite and positive.")
        self.process_initial_K = float(env.get_attr("initial_temperature_K")[0])
        self.target_temperature_K = float(env.get_attr("min_temp_storage")[0])
        self.max_temperature_K = float(env.get_attr("max_temp_storage")[0])
        self.episode_env_steps = int(env.get_attr("n_episode_steps")[0])
        self.episode_start_time = env.get_attr("scenario_time_begin")[0]
        validate_episode_clock(self.episode_start_time, self.episode_env_steps, self.env_step_duration_s)

        if self.reference_mode:
            self.hourly_prices = None
            self.prices = load_episode_prices(env, price_file)
        else:
            self.hourly_prices = load_hourly_prices(env, price_file)
            self.prices = load_episode_prices(env, price_file, hourly_prices=self.hourly_prices)
        observations = env.get_attr("state_config")[0].observations
        self.temperature_index = observations.index("storage_temperature")
        self.ambient_index = observations.index("ambient_temp")
        self.action = 0.0
        self.metadata: dict[str, Any] = {}

        ## Track the most recent control step and solve so the controller can
        ## detect episode resets and determine when another solve is due.
        # previous FMU step, used to detect a new episode.
        self._last_env_step: int | None = None
        self._last_solve_env_step: int | None = None
        self._retry_env_step: int | None = None
        self._solution_quality: str | None = None
        self._solve_id = 0

        ## Store only the shared first-stage plan: each action is held through
        ## its end step, with matching predicted temperatures at interval edges.
        # shared first-stage cooling actions to execute.
        self._plan_actions: list[float] = []
        # FMU step where each planned action interval ends.
        self._interval_end_env_steps: list[int] = []
        # predicted temperatures at the plan’s interval boundaries, used to compare against observed temperatures.
        self._plan_temperatures: list[float] = []

        if price_scenario_source not in {"oracle", "forecaster"}:
            raise ValueError("price_scenario_source must be 'oracle' or 'forecaster'.")
        self.price_scenario_source = price_scenario_source
        self.price_forecast_training_run: Path | None = None
        self.forecast_data: pd.DataFrame | None = None
        self._forecast_snapshots: dict[str, dict[str, Any]] = {}
        if price_scenario_source == "forecaster":
            if price_forecast_training_run is None:
                raise ValueError("forecaster scenarios require price_forecast_training_run.")
            self.price_forecast_training_run = PROJECT_ROOT / price_forecast_training_run
            forecast_config = json.loads((self.price_forecast_training_run / "config.json").read_text(encoding="utf-8"))
            self.forecast_surcharge_EUR_per_kWh = float(forecast_config["surcharge_EUR_per_kWh"])
            self.forecast_vat_rate = float(forecast_config["vat_rate"])
            self.forecast_data = load_data(PROJECT_ROOT / forecast_config["data_dir"])

        # Cached price scenarios and their metadata for the current issue origin
        self._scenario_issue_origin: pd.Timestamp | None = None
        self._scenario_prices: pd.DataFrame | None = None
        self._scenario_probabilities: pd.DataFrame | None = None
        self._scenario_start: pd.Timestamp | None = None
        self._scenario_end: pd.Timestamp | None = None
        if not self.reference_mode:
            self._refresh_scenario_cache(self._issue_origin_for(pd.Timestamp(self.episode_start_time)))

    def _issue_origin_for(self, local_time: pd.Timestamp) -> pd.Timestamp:
        """Return the latest 13:00 Europe/Berlin price-scenario issue time."""
        local_time = pd.Timestamp(local_time)
        if local_time.tzinfo is not None:
            local_time = local_time.tz_convert(LOCAL_TZ).tz_localize(None)
        issue = local_time.normalize() + pd.Timedelta(hours=13)
        if local_time < issue:
            issue -= pd.Timedelta(days=1)
        return issue.tz_localize(LOCAL_TZ)

    def _refresh_scenario_cache(self, issue_origin: pd.Timestamp) -> bool:
        """Generate one cached D+2/D+3 scenario vintage for a 13:00 issue."""

        issue_origin = pd.Timestamp(issue_origin).tz_convert(LOCAL_TZ)
        if issue_origin.hour != 13 or issue_origin.minute or issue_origin.second:
            raise ValueError("Scenario vintages must originate at 13:00 Europe/Berlin.")
        if issue_origin == self._scenario_issue_origin:
            return False

        parameters = dict(self.price_scenario_parameters["generator"])
        parameters["seed"] += issue_origin.date().toordinal()
        if getattr(self, "price_scenario_source", "oracle") == "forecaster":
            scenarios, probabilities = self._forecast_scenarios(
                issue_origin,
                parameters["seed"],
                parameters["n_scenarios"],
                self.price_scenario_parameters["reduction"],
                parameters.get("negative_price_policy", "floor_zero"),
            )
        else:
            scenarios, probabilities = price_scenarios(
                None,
                self.hourly_prices,
                issue_origin,
                surcharge_EUR_per_kWh=0,
                vat_rate=0,
                price_basis="gross",
                reduction=self.price_scenario_parameters["reduction"],
                **parameters,
            )

        self._scenario_issue_origin = issue_origin
        self._scenario_prices = scenarios
        self._scenario_probabilities = probabilities
        self._scenario_start = published_until(issue_origin)
        self._scenario_end = scenarios.index[-1] + pd.Timedelta(hours=1)
        logger.info("Cached price scenarios issued at %s through %s", issue_origin, self._scenario_end)
        return True

    def _forecast_scenarios(
        self,
        issue_origin: pd.Timestamp,
        seed: int,
        n_scenarios: int,
        reduction: dict[str, Any] | None,
        negative_price_policy: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate gross scenarios from the snapshot valid at the issue origin."""
        if self.price_forecast_training_run is None or self.forecast_data is None:
            raise RuntimeError("Forecaster scenarios require a forecast training run.")
        if negative_price_policy not in {"floor_zero", "reject"}:
            raise ValueError("negative_price_policy must be 'floor_zero' or 'reject'.")

        month = issue_origin.tz_convert(LOCAL_TZ).strftime("%Y-%m")
        snapshot = self._forecast_snapshots.get(month)
        if snapshot is None:
            snapshot = joblib.load(self.price_forecast_training_run / "snapshots" / f"{month}.joblib")
            if snapshot["month"] != month:
                raise ValueError(f"Snapshot {month} is labelled {snapshot['month']}.")
            self._forecast_snapshots[month] = snapshot
        if pd.Timestamp(snapshot["cutoff_utc"]) > issue_origin:
            raise ValueError(f"Forecast snapshot {month} is not valid at {issue_origin}.")

        scenarios, probabilities = forecaster_price_scenarios(
            snapshot["model"],
            self.forecast_data,
            issue_origin,
            n_scenarios,
            seed,
            self.forecast_surcharge_EUR_per_kWh,
            self.forecast_vat_rate,
            reduction=reduction,
        )

        negative = int((scenarios < 0).to_numpy().sum())
        if negative and negative_price_policy == "reject":
            raise ValueError(f"{negative} forecast gross prices are negative.")
        if negative:
            logger.warning("Floored %s negative forecast gross prices to zero.", negative)
            scenarios = scenarios.clip(lower=0)
        return scenarios, probabilities

    def _horizon_end_env_step(self, env_step: int) -> int:
        """End the horizon at the active vintage boundary or episode deadline."""
        if self._scenario_end is None:
            raise RuntimeError("Price scenario cache has not been initialized.")
        cache_end_local = self._scenario_end.tz_convert(LOCAL_TZ).tz_localize(None)
        cache_end_position = (
            cache_end_local - pd.Timestamp(self.episode_start_time)
        ).total_seconds() / self.env_step_duration_s
        cache_end_env_step = round(cache_end_position)
        if not np.isclose(cache_end_position, cache_end_env_step):
            raise ValueError("Cached scenario coverage does not align with FMU steps.")
        limited_end = min(self.episode_env_steps, cache_end_env_step)
        if limited_end <= env_step:
            raise RuntimeError("No optimization horizon remains within cached price coverage.")
        return limited_end

    def _scenarios_for_intervals(
        self,
        timestamps: pd.DatetimeIndex,
    ) -> tuple[pd.DataFrame, pd.DataFrame, int]:
        """Select hourly prices and count intervals before the publication boundary."""
        if (
            self._scenario_prices is None
            or self._scenario_probabilities is None
            or self._scenario_start is None
            or self._scenario_end is None
        ):
            raise RuntimeError("Price scenario cache has not been initialized.")

        names = self._scenario_probabilities["scenario"].tolist()
        if not timestamps.is_monotonic_increasing or not timestamps.is_unique:
            raise ValueError("Prediction intervals must have ordered, unique timestamps.")
        missing = timestamps[~timestamps.isin(self._scenario_prices.index)]
        if len(missing):
            raise ValueError(f"No cached scenario prices cover interval {missing[0]}.")
        first_stage_length = int(timestamps.searchsorted(self._scenario_start))
        if first_stage_length == 0:
            raise ValueError("The prediction horizon must start within published prices.")
        scenarios = self._scenario_prices.loc[timestamps, names].copy()
        return scenarios, self._scenario_probabilities.copy(), first_stage_length

    def control_rules(self, observation: np.ndarray) -> np.ndarray:
        """Check the target and reoptimization triggers at every FMU step."""

        env_step = self.env.get_attr("n_steps")[0]
        publish_realized_prices(self.env, self.prices, env_step)

        # A lower step count indicates a new episode; discard its previous plan.
        if self._last_env_step is not None and env_step < self._last_env_step:
            self._last_solve_env_step = None
            self._retry_env_step = None
            self._solution_quality = None
            self._solve_id = 0
            self._plan_actions = []
            self._interval_end_env_steps = []
            self._plan_temperatures = []
            self._previous_plan = {}

        self._last_env_step = env_step
        temperature = float(observation[self.temperature_index])
        if self.reference_mode:
            self.action = float(temperature > self.target_temperature_K)
            self.metadata = {
                "status": "reference_cooling" if self.action else "target_reached",
            }
            return np.array([self.action])

        ambient = float(observation[self.ambient_index])
        now = pd.Timestamp(self.episode_start_time) + pd.Timedelta(seconds=env_step * self.env_step_duration_s)

        # Once the physical target is reached, stop cooling regardless of plan.
        if temperature <= self.target_temperature_K:
            self.action = 0.0
            self.metadata = {"status": "target_reached"}
        else:
            # A new vintage becomes available at each daily 13:00 issue time.
            issue_origin = self._issue_origin_for(now)
            scenario_refreshed = self._refresh_scenario_cache(issue_origin)

            mpc_interval = bisect_right(self._interval_end_env_steps, env_step)
            has_plan = mpc_interval < len(self._plan_actions)
            retry_due = (
                self._solution_quality in {"suboptimal", "no_solution"}
                and self._retry_env_step is not None
                and env_step >= self._retry_env_step
            )

            # Compare the observation against the interpolated shared-stage trajectory.
            deviation = False
            if has_plan and self._plan_temperatures:
                start_env_step = (
                    self._last_solve_env_step if mpc_interval == 0
                    else self._interval_end_env_steps[mpc_interval - 1]
                )
                if start_env_step is None:
                    raise RuntimeError("A stochastic plan has no optimization start.")
                fraction = (env_step - start_env_step) / (
                    self._interval_end_env_steps[mpc_interval] - start_env_step
                )
                predicted = self._plan_temperatures[mpc_interval] + fraction * (
                    self._plan_temperatures[mpc_interval + 1] - self._plan_temperatures[mpc_interval]
                )
                deviation = abs(temperature - predicted) > self.temperature_deviation_threshold_K

            if self._last_solve_env_step is None or retry_due or deviation or scenario_refreshed:
                reason = (
                    "new_vintage"
                    if scenario_refreshed
                    else "temperature_deviation"
                    if deviation
                    else "retry_interval"
                    if retry_due
                    else "initial"
                )
                self._solve_id += 1
                logger.info("Starting solve %d at environment step %d: %s", self._solve_id, env_step, reason)
                self._last_solve_env_step = env_step
                self._optimize(env_step, temperature, ambient, solve_id=self._solve_id, reason=reason)
            elif not has_plan and self._solution_quality != "no_solution":
                raise RuntimeError("The accepted first-stage plan ended before a new scenario vintage.")
            elif self._solution_quality == "no_solution":
                self.action = 1.0
            else:
                self.action = self._plan_actions[mpc_interval]
                self.metadata["mpc_interval"] = mpc_interval
                if self._plan_temperatures:
                    self.metadata["predicted_temperature_at_mpc_interval_end_K"] = self._plan_temperatures[mpc_interval + 1]

        # Expose solve and prediction details to the FMU trajectory recorder.
        self.env.set_attr("controller_metadata", self.metadata)

        return np.array([self.action])

    def _optimize(
        self, env_step: int, env_temperature: float, ambient_temperature: float,
        *, solve_id: int, reason: str,
    ) -> None:
        """Build scenarios for the remaining horizon and solve the native SCIP model."""

        # Align variable-duration control intervals with the remaining FMU run.
        horizon_end_env_step = self._horizon_end_env_step(env_step)
        interval_durations_s, interval_end_env_steps = build_clock_hour_intervals(
            self.episode_start_time, env_step, horizon_end_env_step, self.env_step_duration_s
        )
        if not interval_durations_s:
            raise ValueError("Cannot optimize an empty prediction horizon.")
        interval_start_env_steps = [env_step, *interval_end_env_steps[:-1]]
        self._retry_env_step = (
            interval_end_env_steps[self.retry_after_mpc_intervals - 1]
            if len(interval_end_env_steps) >= self.retry_after_mpc_intervals else None
        )

        # The environment stores local naive timestamps; convert interval starts
        # to UTC for the provider-shaped hourly scenario table.
        local_starts = [
            pd.Timestamp(self.episode_start_time + timedelta(seconds=start * self.env_step_duration_s))
            for start in interval_start_env_steps
        ]
        if any(timestamp.tzinfo is not None for timestamp in local_starts):
            raise ValueError("FMU scenario timestamps must be naive local Europe/Berlin time.")
        timestamps = pd.DatetimeIndex(local_starts).tz_localize(LOCAL_TZ).tz_convert("UTC").floor("h")
        if not timestamps.is_unique:
            raise ValueError("Prediction intervals must map to unique UTC clock hours.")

        # Use each interval's hourly price and share decisions through published prices.
        scenarios, probabilities, first_stage_length = self._scenarios_for_intervals(timestamps)

        # Use the intermediate curve before the deadline and the physical
        # target-plus-tolerance requirement for a horizon reaching the deadline.
        is_deadline = horizon_end_env_step == self.episode_env_steps
        current_target_temp = get_intermediate_target_temperature(
            self.process_initial_K,
            self.target_temperature_K - 0.2, # By aiming for the offset-adjusted target temperature, we are being conservative and ensuring we do achieve the desired cooling temperature. # TODO: Consider making this offset configurable.
            horizon_end_env_step,
            self.episode_env_steps,
            power=self.intermediate_target_power,
        ) 

        parameters = dict(self.optim_model_parameters)
        deadline_state = len(interval_durations_s) if is_deadline else None
        if current_target_temp >= env_temperature:
            # State 0 already satisfies the milestone; represent that with an upper threshold.
            deadline_state = 1

        # Build identical physical inputs for every scenario; only their prices
        # vary, with shared first-stage actions enforced by the stochastic model.
        upper = max(self.max_temperature_K, env_temperature)
        points = sample_temperature_breakpoints(upper, 
                                                current_target_temp - self.target_temperature_offset_K, 
                                                self.breakpoint_resolution)
        logger.info("Running stochastic cooling optimization from environment temperature: %s, current target temperature: %s", env_temperature, current_target_temp)
        physical = CoolingConfig(
            initial_temperature_K=env_temperature,
            target_temperature_K=current_target_temp,
            target_temperature_tolerance_K=0.0, # Not useful in this context, the lowest breakpoint will define the effective tolerance
            temperature_breakpoints_K=points,
            prices_EUR_per_kWh=scenarios.iloc[:, 0].tolist(),
            interval_durations_s=interval_durations_s,
            ambient_temperatures_K=[ambient_temperature] * len(interval_durations_s),
            **parameters,
        )

        config = StochasticCoolingConfig(
            physical=physical,
            prices_EUR_per_kWh=[scenarios[name].tolist() for name in scenarios.columns],
            probabilities=probabilities["probability"].tolist(),
            first_stage_intervals=first_stage_length,
            deadline_state=deadline_state,
        )

        # Replay the last accepted plan (matched by interval end step) as a warm start.
        previous_actions = None
        if self.solver_options["use_heuristic_start"] and self._previous_plan:
            previous_actions = [
                [
                    self._previous_plan[end][s] if end in self._previous_plan else None
                    for end in interval_end_env_steps
                ]
                for s in range(len(config.probabilities))
            ]
            if all(action is None for row in previous_actions for action in row):
                previous_actions = None

        optimizer = SCIPStochasticCoolingOptimizer(
            config,
            previous_actions=previous_actions,
            **self.solver_options,
        )
        result = optimizer.solve(optimizer.build())

        # Discard stale schedules before handling this solve's outcome.
        self._plan_actions = []
        self._interval_end_env_steps = []
        self._plan_temperatures = []

        self._solution_quality = (
            "optimal" if result.accepted and result.status == "optimal"
            else "within_gap" if (
                result.accepted
                and result.dual_bound_EUR is not None
                and result.relative_gap is not None
                and isfinite(result.dual_bound_EUR)
                and isfinite(result.relative_gap)
                and result.relative_gap <= self.solver_options["relative_gap"]
            )
            else "suboptimal" if result.accepted else "no_solution"
        )
        solve_record = {
            "solve_id": solve_id,
            "env_step": env_step,
            "timestamp": local_starts[0],
            "reason": reason,
            "solver_status": result.status,
            "solution_quality": self._solution_quality,
            "accepted": result.accepted,
            "solver_gap_ratio": result.relative_gap,
            "objective_EUR": result.objective_EUR,
            "dual_bound_EUR": result.dual_bound_EUR,
            "warm_start_retained": result.warm_start_submitted,
            "first_stage_mpc_intervals": first_stage_length,
            "horizon_mpc_intervals": len(interval_durations_s),
            "horizon_end_env_step": horizon_end_env_step,
            "retry_env_step": (
                self._retry_env_step
                if self._solution_quality in {"suboptimal", "no_solution"} else None
            ),
        }
        self.metadata = {
            "solve_id": solve_id,
            "mpc_interval": None,
            "solution_quality": self._solution_quality,
            "predicted_ambient_temperature_K": ambient_temperature,
            "milestone_temperature_K": current_target_temp,
            "solver_gap_ratio": result.relative_gap,
            "solve_record": solve_record,
            "plan_records": [],
        }
        if not result.accepted:
            self.action = 1.0
            self.metadata["status"] = f"fallback: {result.status}"
            logger.warning("Stochastic MPC fallback at environment step %s: %s", env_step, result.status)
            return

        if result.cooling_on is None or result.temperature_K is None or result.power_kW is None:
            raise RuntimeError("Accepted SCIP solution has no trajectories.")

        # Keep only common first-stage decisions; recourse actions remain
        # predictions and are never applied before the next re-optimization.
        self._plan_actions = [float(action) for action in result.cooling_on[0][:first_stage_length]]
        self._previous_plan = {
            end: [result.cooling_on[s][i] for s in range(len(probabilities))]
            for i, end in enumerate(interval_end_env_steps)
        }
        self._interval_end_env_steps = interval_end_env_steps[:first_stage_length]
        self._plan_temperatures = result.temperature_K[0][:first_stage_length + 1]
        self.action = self._plan_actions[0]

        plan_records = []
        for scenario_index, scenario in enumerate(scenarios.columns):
            for mpc_interval, duration_s in enumerate(interval_durations_s):
                plan_records.append({
                    "solve_id": solve_id,
                    "scenario": scenario,
                    "probability": probabilities["probability"].iloc[scenario_index],
                    "mpc_interval": mpc_interval,
                    "interval_start_env_step": interval_start_env_steps[mpc_interval],
                    "interval_end_env_step": interval_end_env_steps[mpc_interval],
                    "interval_start_timestamp": local_starts[mpc_interval],
                    "interval_end_timestamp": local_starts[mpc_interval] + pd.Timedelta(seconds=duration_s),
                    "duration_s": duration_s,
                    "first_stage": mpc_interval < first_stage_length,
                    "price_EUR_per_kWh": scenarios.iloc[mpc_interval, scenario_index],
                    "predicted_temperature_start_K": result.temperature_K[scenario_index][mpc_interval],
                    "predicted_temperature_end_K": result.temperature_K[scenario_index][mpc_interval + 1],
                    "cooling_on": result.cooling_on[scenario_index][mpc_interval],
                    "thermal_power_kW": result.power_kW[scenario_index][mpc_interval],
                })
        self.metadata.update({
            "status": result.status,
            "mpc_interval": 0,
            "predicted_temperature_at_mpc_interval_end_K": self._plan_temperatures[1],
            "scenario_count": len(probabilities),
            "scenario_probabilities": json.dumps(dict(zip(probabilities["scenario"], probabilities["probability"]))),
            "plan_records": plan_records,
        })
