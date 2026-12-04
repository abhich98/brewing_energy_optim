"""Closed-loop stochastic SCIP MPC with oracle-backed simulated price scenarios."""

from __future__ import annotations

from bisect import bisect_right
from datetime import timedelta
import json
from math import isfinite
from typing import Any, Mapping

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
from forecasting.simulator import price_scenarios, published_until

logger = get_logger().getChild(__name__)


def get_intermediate_target_temperature(
    initial_K: float,
    target_K: float,
    horizon_end_step: int,
    deadline_step: int,
    power: float = 4
) -> float:
    """Calculate the intermediate upper threshold using a power curve."""

    fraction = min(1.0, max(0.0, horizon_end_step / deadline_step))
    curve = initial_K + (1 - (1 - fraction) ** power) * (target_K - initial_K)
    return max(target_K, curve)


def validate_episode_clock(start: Any, steps: int, sampling_time: float) -> None:
    """Reject episodes whose naive local clock cannot represent elapsed FMU time."""
    timestamps = pd.date_range(start, periods=steps + 1, freq=pd.Timedelta(seconds=sampling_time))
    if timestamps.tz is not None:
        raise ValueError("FMU scenario timestamps must be naive local Europe/Berlin time.")

    localized = timestamps.tz_localize(LOCAL_TZ, ambiguous="NaT", nonexistent="NaT")
    if localized.isna().any() or not (
        localized[1:] - localized[:-1] == pd.Timedelta(seconds=sampling_time)
    ).all():
        raise ValueError("FMU episodes crossing a daylight-saving transition are not supported.")


class StochasticCoolingController(RuleBased):
    """Plan SCIP cooling decisions and apply only shared first-stage actions.
    
    - steps represent the discrete time steps of the FMU simulation.
    - intervals represent the discrete first-stage intervals for the shared plan.
    """

    def __init__(
        self,
        policy: type[BasePolicy],
        env: VecEnv,
        verbose: int = 1,
        *,
        cooling_milp: Mapping[str, Any],
        price_scenario_simulator: Mapping[str, Any],
        price_file: str,

        interval_duration_s: float = 3600,
        # Replanning triggers use elapsed FMU steps and predicted temperature deviation.
        reoptimization_after: float = 1,
        temperature_deviation_threshold_K: float = 0.2,
        target_temperature_offset_K: float = 1.0,
        solver_time_limit_s: float = 60,
        solver_relative_gap: float = 0.05,
        solution_acceptance_criteria: str = "relative_gap",
        save_solver_diagnostics: bool = False,
        **kwargs: Any,
    ) -> None:
        if "relative_gap" in kwargs:
            raise ValueError("Use solver_relative_gap and solution_acceptance_criteria instead of relative_gap.")
        super().__init__(policy=policy, env=env, verbose=verbose, **kwargs)

        if env.num_envs != 1:
            raise ValueError("StochasticCoolingController requires exactly one environment.")
        values = (interval_duration_s, reoptimization_after, solver_time_limit_s)
        if not all(isfinite(x) and x > 0 for x in values):
            raise ValueError("Interval duration, reoptimization interval and solver time limit must be finite and positive.")
        if not all(isfinite(x) and x >= 0 for x in (temperature_deviation_threshold_K, target_temperature_offset_K)):
            raise ValueError("Temperature deviation and target temperature offset must be finite and nonnegative.")
        validate_solver_settings(solver_relative_gap, solution_acceptance_criteria)
        if not isinstance(save_solver_diagnostics, bool):
            raise ValueError("save_solver_diagnostics must be a boolean.")

        self.sampling_time = float(env.get_attr("sampling_time")[0])
        if not isfinite(self.sampling_time) or self.sampling_time <= 0:
            raise ValueError("FMU sampling time must be finite and positive.")
        reoptimization_steps = reoptimization_after * interval_duration_s / self.sampling_time
        if round(reoptimization_steps) < 1 or not np.isclose(reoptimization_steps, round(reoptimization_steps)):
            raise ValueError("Reoptimization interval must align with FMU steps.")
        self.reoptimization_steps = int(round(reoptimization_steps))

        self.interval_duration_s = interval_duration_s
        self.temperature_deviation_threshold_K = temperature_deviation_threshold_K
        self.target_temperature_offset_K = target_temperature_offset_K
        self.solver_time_limit_s = solver_time_limit_s
        self.solver_relative_gap = solver_relative_gap
        self.solution_acceptance_criteria = solution_acceptance_criteria
        self.save_solver_diagnostics = save_solver_diagnostics
        self.optim_model_parameters = dict(cooling_milp)
        self.price_simulator_parameters = dict(price_scenario_simulator)

        self.breakpoint_resolution = float(self.optim_model_parameters.pop("max_temperature_breakpoints_res_K"))
        if not isfinite(self.breakpoint_resolution) or self.breakpoint_resolution <= 0:
            raise ValueError("Breakpoint resolution must be finite and positive.")
        self.process_initial_K = float(env.get_attr("initial_temperature_K")[0])
        self.target_temperature_K = float(env.get_attr("min_temp_storage")[0])
        self.max_temperature_K = float(env.get_attr("max_temp_storage")[0])
        self.episode_steps = int(env.get_attr("n_episode_steps")[0])
        self.start_time = env.get_attr("scenario_time_begin")[0]
        validate_episode_clock(self.start_time, self.episode_steps, self.sampling_time)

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
        self._last_step: int | None = None 
        # step of the most recent solve, used to determine when reoptimization is due.
        self._last_optimization_step: int | None = None

        ## Store only the shared first-stage plan: each action is held through
        ## its end step, with matching predicted temperatures at interval edges.
        # shared first-stage cooling actions to execute.
        self._plan_actions: list[float] = []
        # FMU step where each planned action interval ends.
        self._plan_end_steps: list[int] = []
        # predicted temperatures at the plan’s interval boundaries, used to compare against observed temperatures.
        self._plan_temperatures: list[float] = []

        # Cached price scenarios and their metadata for the current issue origin
        self._scenario_issue_origin: pd.Timestamp | None = None
        self._scenario_prices: pd.DataFrame | None = None
        self._scenario_probabilities: pd.DataFrame | None = None
        self._scenario_start: pd.Timestamp | None = None
        self._scenario_end: pd.Timestamp | None = None
        self._refresh_scenario_cache(self._issue_origin_for(pd.Timestamp(self.start_time)))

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

        parameters = dict(self.price_simulator_parameters)
        parameters["seed"] += issue_origin.date().toordinal()
        scenarios, probabilities = price_scenarios(
            None,
            self.hourly_prices,
            issue_origin,
            surcharge_EUR_per_kWh=0,
            vat_rate=0,
            price_basis="gross",
            **parameters,
        )

        self._scenario_issue_origin = issue_origin
        self._scenario_prices = scenarios
        self._scenario_probabilities = probabilities
        self._scenario_start = published_until(issue_origin)
        self._scenario_end = scenarios.index[-1] + pd.Timedelta(hours=1)
        logger.info("Cached price scenarios issued at %s through %s", issue_origin, self._scenario_end)
        return True

    def _horizon_end_step(self, step: int) -> int:
        """End the horizon at the active vintage boundary or episode deadline."""
        if self._scenario_end is None:
            raise RuntimeError("Price scenario cache has not been initialized.")
        cache_end_local = self._scenario_end.tz_convert(LOCAL_TZ).tz_localize(None)
        cache_end_position = (
            cache_end_local - pd.Timestamp(self.start_time)
        ).total_seconds() / self.sampling_time
        cache_end_step = round(cache_end_position)
        if not np.isclose(cache_end_position, cache_end_step):
            raise ValueError("Cached scenario coverage does not align with FMU steps.")
        limited_end = min(self.episode_steps, cache_end_step)
        if limited_end <= step:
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
        """Check the target and elapsed reoptimization interval at every FMU step."""

        step = self.env.get_attr("n_steps")[0]
        mpc_interval = (self.start_time.minute * 60 + step * self.sampling_time) // self.interval_duration_s
        publish_realized_prices(self.env, self.prices, step)

        # A lower step count indicates a new episode; discard its previous plan.
        if self._last_step is not None and step < self._last_step:
            self._last_optimization_step = None
            self._plan_actions = []
            self._plan_end_steps = []
            self._plan_temperatures = []

        self._last_step = step
        temperature = float(observation[self.temperature_index])
        ambient = float(observation[self.ambient_index])
        now = pd.Timestamp(self.start_time) + pd.Timedelta(seconds=step * self.sampling_time)

        # Once the physical target is reached, stop cooling regardless of plan.
        if temperature <= self.target_temperature_K:
            self.action = 0.0
            self.metadata = {"status": "target_reached"}
        else:
            # A new vintage becomes available at each daily 13:00 issue time.
            issue_origin = self._issue_origin_for(now)
            scenario_refreshed = self._refresh_scenario_cache(issue_origin)

            # Reuse the current shared action unless time, prediction error, or
            # exhaustion of the executable plan calls for a new optimization.
            interval = bisect_right(self._plan_end_steps, step)
            has_plan = interval < len(self._plan_actions)
            due = (
                self._last_optimization_step is None
                or step - self._last_optimization_step >= self.reoptimization_steps
            )

            # Check if the predicted temperature deviates from the observed temperature beyond the allowed threshold.
            deviation = False
            if has_plan and self._plan_temperatures:
                start = self._last_optimization_step if interval == 0 else self._plan_end_steps[interval - 1]
                if start is None:
                    raise RuntimeError("A stochastic plan has no optimization start.")
                fraction = (step - start) / (self._plan_end_steps[interval] - start)
                predicted = self._plan_temperatures[interval] + fraction * (
                    self._plan_temperatures[interval + 1] - self._plan_temperatures[interval]
                )
                deviation = abs(temperature - predicted) > self.temperature_deviation_threshold_K

            if due or deviation or not has_plan or scenario_refreshed:
                reason = (
                    "new 13:00 scenario vintage"
                    if scenario_refreshed
                    else "temperature deviation"
                    if deviation
                    else "optimization is due"
                    if due
                    else "no plan"
                )
                logger.info(
                    "Re-optimizing at FMU step %d (interval %d) because: %s",
                    step,
                    mpc_interval,
                    reason,
                )
                self._last_optimization_step = step
                self._optimize(step, temperature, ambient)
            else:
                self.action = self._plan_actions[interval]
                if self._plan_temperatures:
                    self.metadata["predicted_temperature_next_K"] = self._plan_temperatures[interval + 1]

        # Expose solve and prediction details to the FMU trajectory recorder.
        self.env.set_attr("controller_metadata", self.metadata)

        return np.array([self.action])

    def _optimize(self, step: int, env_temperature: float, ambient_temperature: float) -> None:
        """Build scenarios for the remaining horizon and solve the native SCIP model."""

        # Align variable-duration control intervals with the remaining FMU run.
        end_step = self._horizon_end_step(step)
        durations, end_steps = build_clock_hour_intervals(self.start_time, step, end_step, self.sampling_time)
        if not durations:
            raise ValueError("Cannot optimize an empty prediction horizon.")
        starts = [step, *end_steps[:-1]]

        # The environment stores local naive timestamps; convert interval starts
        # to UTC for the provider-shaped hourly scenario table.
        local_starts = [
            pd.Timestamp(self.start_time + timedelta(seconds=start * self.sampling_time))
            for start in starts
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
        is_deadline = end_step == self.episode_steps
        current_target_temp = self.target_temperature_K if is_deadline else get_intermediate_target_temperature(
            self.process_initial_K,
            self.target_temperature_K,
            end_step,
            self.episode_steps,
        )
        parameters = dict(self.optim_model_parameters)
        deadline_state = len(durations) if is_deadline else None
        if current_target_temp >= env_temperature:
            # State 0 already satisfies the milestone; represent that with an upper threshold.
            deadline_state = 1

        # Build identical physical inputs for every scenario; only their prices
        # vary, with shared first-stage actions enforced by the stochastic model.
        upper = max(self.max_temperature_K, env_temperature)
        points = sample_temperature_breakpoints(upper, 
                                                self.target_temperature_K - self.target_temperature_offset_K, 
                                                self.breakpoint_resolution)
        physical = CoolingConfig(
            initial_temperature_K=env_temperature,
            target_temperature_K=current_target_temp,
            target_temperature_tolerance_K=0.0, # Not useful in this context, the lowest breakpoint will define the effective tolerance
            temperature_breakpoints_K=points,
            prices_EUR_per_kWh=scenarios.iloc[:, 0].tolist(),
            interval_durations_s=durations,
            ambient_temperatures_K=[ambient_temperature] * len(durations),
            **parameters,
        )

        config = StochasticCoolingConfig(
            physical=physical,
            prices_EUR_per_kWh=[scenarios[name].tolist() for name in scenarios.columns],
            probabilities=probabilities["probability"].tolist(),
            first_stage_intervals=first_stage_length,
            deadline_state=deadline_state,
        )

        optimizer = SCIPStochasticCoolingOptimizer(
            config,
            time_limit_s=self.solver_time_limit_s,
            relative_gap=self.solver_relative_gap,
            solution_acceptance_criteria=self.solution_acceptance_criteria,
            save_diagnostics=self.save_solver_diagnostics,
        )
        result = optimizer.solve(optimizer.build())

        # Discard stale schedules before handling this solve's outcome.
        self._plan_actions = []
        self._plan_end_steps = []
        self._plan_temperatures = []

        if not result.accepted:
            # A failed solve falls back to cooling and retries at the next
            # configured trigger instead of reusing an invalid optimization.
            self.action = 1.0
            self._plan_actions = [1.0]
            self._plan_end_steps = end_steps[:1]
            self.metadata = {
                "status": f"fallback: {result.status}",
                "predicted_ambient_temperature_K": ambient_temperature,
                "milestone_temperature_K": current_target_temp,
                "solver_gap_ratio": result.relative_gap,
            }
            logger.warning("Stochastic MPC fallback at step %s: %s", step, result.status)
            return

        if result.cooling_on is None or result.temperature_K is None:
            raise RuntimeError("Accepted SCIP solution has no trajectories.")

        # Keep only common first-stage decisions; recourse actions remain
        # predictions and are never applied before the next re-optimization.
        self._plan_actions = [float(action) for action in result.cooling_on[0][:first_stage_length]]
        self._plan_end_steps = end_steps[:first_stage_length]
        self._plan_temperatures = result.temperature_K[0][:first_stage_length + 1]
        self.action = self._plan_actions[0]

        self.metadata = {
            "status": result.status,
            "predicted_temperature_next_K": self._plan_temperatures[1],
            "predicted_ambient_temperature_K": ambient_temperature,
            "milestone_temperature_K": current_target_temp,
            "solver_gap_ratio": result.relative_gap,
            "scenario_count": len(probabilities),
            "scenario_probabilities": json.dumps(dict(zip(probabilities["scenario"], probabilities["probability"]))),
        }
