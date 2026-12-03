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
from cooling_model.milp import CoolingConfig
from cooling_model.stochastic_milp import StochasticCoolingConfig
from cooling_model.stochastic_milp_scip import SCIPStochasticCoolingOptimizer
from forecasting import LOCAL_TZ
from forecasting.simulator import price_scenarios, published_until
from forecasting.features import get_local_origin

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

        interval_duration_s: float = 3600,
        horizon_intervals: float = 72,
        first_stage_intervals: int = 24,
        # Replanning triggers use elapsed FMU steps and predicted temperature deviation.
        reoptimization_after: float = 1,
        temperature_deviation_threshold_K: float = 0.2,
        target_temperature_offset_K: float = -1.0,
        solver_time_limit_s: float = 60,
        relative_gap: float = 0.05,
        **kwargs: Any,
    ) -> None:
        super().__init__(policy=policy, env=env, verbose=verbose, **kwargs)

        if env.num_envs != 1:
            raise ValueError("StochasticCoolingController requires exactly one environment.")
        values = (horizon_intervals, reoptimization_after, solver_time_limit_s)
        if not all(isfinite(x) and x > 0 for x in values):
            raise ValueError("Horizon, reoptimization interval and solver time limit must be finite and positive.")
        if not all(isfinite(x) and x >= 0 for x in (temperature_deviation_threshold_K, target_temperature_offset_K)):
            raise ValueError("Temperature deviation and target temperature offset must be finite and nonnegative.")
        if not isinstance(first_stage_intervals, int) or first_stage_intervals < 1:
            raise ValueError("first_stage_intervals must be a positive integer.")
        if not isfinite(relative_gap) or not 0 <= relative_gap <= 1:
            raise ValueError("relative_gap must be between zero and one.")

        self.sampling_time = float(env.get_attr("sampling_time")[0])
        horizon_steps = horizon_intervals * interval_duration_s / self.sampling_time
        reoptimization_steps = reoptimization_after * interval_duration_s / self.sampling_time
        if (round(horizon_steps) < 1 or round(reoptimization_steps) < 1
                or not np.isclose(horizon_steps, round(horizon_steps))
                or not np.isclose(reoptimization_steps, round(reoptimization_steps))):
            raise ValueError("Horizon and reoptimization interval must align with FMU steps.")
        self.horizon_steps = int(round(horizon_steps))
        self.reoptimization_steps = int(round(reoptimization_steps))

        self.first_stage_intervals = first_stage_intervals
        self.temperature_deviation_threshold_K = temperature_deviation_threshold_K
        self.target_temperature_offset_K = target_temperature_offset_K
        self.solver_time_limit_s = solver_time_limit_s
        self.relative_gap = relative_gap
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

        self.prices = np.asarray(env.get_attr("prices_EUR_per_kWh")[0], dtype=float)
        if len(self.prices) != self.episode_steps + 1 or not np.isfinite(self.prices).all():
            raise ValueError("Realized prices must cover the complete FMU episode.")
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


        self._plan_actions: list[float] = []
        self._plan_end_steps: list[int] = []
        self._plan_temperatures: list[float] = []

        self._prices_issue_origin: pd.Timestamp | None = None
        self._price_scenarios: pd.DataFrame | None = None
        self._price_scenario_probabilities: pd.DataFrame | None = None
        self._scenario_start: pd.Timestamp | None = None
        self._scenario_end: pd.Timestamp | None = None
        self._refresh_scenario_cache(get_local_origin(pd.Timestamp(self.start_time).date()))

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
        if issue_origin == self._prices_issue_origin:
            return False

        scenario_start = published_until(issue_origin)
        episode_end = pd.Timestamp(self.start_time) + pd.Timedelta(
            seconds=self.episode_steps * self.sampling_time
        )
        episode_end = episode_end.tz_localize(LOCAL_TZ).tz_convert("UTC").ceil("h")
        issue_end = pd.Timestamp(
            issue_origin.date() + timedelta(days=4), tz=LOCAL_TZ
        ).tz_convert("UTC")
        scenario_end = min(episode_end, issue_end)

        scenario_names = [
            f"scenario_{i:03d}"
            for i in range(self.price_simulator_parameters["n_scenarios"])
        ]
        if scenario_end > scenario_start:
            hourly_index = pd.date_range(scenario_start, scenario_end, freq="h", inclusive="left")
            episode_start = pd.Timestamp(self.start_time)
            reference_prices = []
            for timestamp in hourly_index:
                local_start = timestamp.tz_convert(LOCAL_TZ).tz_localize(None)
                step_position = (local_start - episode_start).total_seconds() / self.sampling_time
                step = round(step_position)
                if not np.isclose(step_position, step) or not 0 <= step < len(self.prices):
                    raise ValueError("Scenario reference prices do not cover the issue horizon.")
                reference_prices.append(float(self.prices[step]))

            reference = pd.DataFrame(
                {"price_EUR_per_kWh": reference_prices},
                index=hourly_index,
            )
            seed = self.price_simulator_parameters["seed"] + issue_origin.date().toordinal()
            simulator_parameters = {
                key: value
                for key, value in self.price_simulator_parameters.items()
                if key not in {"seed", "n_scenarios"}
            }
            self._scenario_prices, self._scenario_probabilities = price_scenarios(
                None,
                reference,
                issue_origin,
                n_scenarios=self.price_simulator_parameters["n_scenarios"],
                seed=seed,
                surcharge_EUR_per_kWh=0,
                vat_rate=0,
                price_basis="gross",
                **simulator_parameters,
            )
        else:
            self._scenario_prices = pd.DataFrame(columns=scenario_names, dtype=float)
            count = len(scenario_names)
            self._scenario_probabilities = pd.DataFrame({
                "scenario": scenario_names,
                "probability": np.full(count, 1 / count),
            })

        self._scenario_issue_origin = issue_origin
        self._scenario_start = scenario_start
        self._scenario_end = scenario_end
        logger.info("Cached price scenarios issued at %s through %s", issue_origin, scenario_end)
        return True

    def _limit_horizon_to_cache(self, step: int, end_step: int) -> int:
        """Keep the optimization horizon within the active vintage's price coverage."""
        if self._scenario_end is None:
            raise RuntimeError("Price scenario cache has not been initialized.")
        cache_end_local = self._scenario_end.tz_convert(LOCAL_TZ).tz_localize(None)
        cache_end_position = (
            cache_end_local - pd.Timestamp(self.start_time)
        ).total_seconds() / self.sampling_time
        cache_end_step = round(cache_end_position)
        if not np.isclose(cache_end_position, cache_end_step):
            raise ValueError("Cached scenario coverage does not align with FMU steps.")
        limited_end = min(end_step, self.episode_steps, cache_end_step)
        if limited_end <= step:
            raise RuntimeError("No optimization horizon remains within cached price coverage.")
        return limited_end

    def _scenarios_for_intervals(
        self,
        timestamps: pd.DatetimeIndex,
        realized_prices: list[float],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Combine current published prices with the cached scenario vintage."""
        if (
            self._scenario_prices is None
            or self._scenario_probabilities is None
            or self._scenario_start is None
            or self._scenario_end is None
        ):
            raise RuntimeError("Price scenario cache has not been initialized.")

        names = self._scenario_probabilities["scenario"].tolist()
        rows = []
        for timestamp, realized_price in zip(timestamps, realized_prices):
            if timestamp < self._scenario_start:
                rows.append([realized_price] * len(names))
            elif timestamp >= self._scenario_end or timestamp not in self._scenario_prices.index:
                raise ValueError(f"No cached scenario prices cover interval {timestamp}.")
            else:
                rows.append(self._scenario_prices.loc[timestamp, names].tolist())
        scenarios = pd.DataFrame(rows, index=timestamps, columns=names)
        return scenarios, self._scenario_probabilities.copy()

    def control_rules(self, observation: np.ndarray) -> np.ndarray:
        """Check the target and elapsed reoptimization interval at every FMU step."""

        step = self.env.get_attr("n_steps")[0]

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
                    "Re-optimizing at step %d (interval %d) because: %s",
                    step,
                    interval,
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
        end_step = self._limit_horizon_to_cache(
            step,
            min(step + self.horizon_steps, self.episode_steps),
        )
        durations, end_steps = build_clock_hour_intervals(self.start_time, step, end_step, self.sampling_time)
        if not durations:
            raise ValueError("Cannot optimize an empty prediction horizon.")
        starts = [step, *end_steps[:-1]]
        interval_prices = [
            float(np.mean(self.prices[start + 1 : end + 1]))
            for start, end in zip(starts, end_steps)
        ]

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

        # Published hours are refreshed from actual prices; D+2/D+3 remain
        # fixed to the cached scenario vintage until the next 13:00 issue.
        scenarios, probabilities = self._scenarios_for_intervals(timestamps, interval_prices)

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
        stage_length = min(self.first_stage_intervals, len(durations))

        config = StochasticCoolingConfig(
            physical=physical,
            prices_EUR_per_kWh=[scenarios[name].tolist() for name in scenarios.columns],
            probabilities=probabilities["probability"].tolist(),
            first_stage_intervals=stage_length,
            deadline_state=deadline_state,
        )

        optimizer = SCIPStochasticCoolingOptimizer(
            config,
            time_limit_s=self.solver_time_limit_s,
            relative_gap=self.relative_gap,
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
        self._plan_actions = [float(action) for action in result.cooling_on[0][:stage_length]]
        self._plan_end_steps = end_steps[:stage_length]
        self._plan_temperatures = result.temperature_K[0][:stage_length + 1]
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
