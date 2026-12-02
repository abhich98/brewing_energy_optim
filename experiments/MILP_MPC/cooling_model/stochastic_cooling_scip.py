"""Native SCIP implementation of the two-stage stochastic cooling MILP."""

from __future__ import annotations

import logging
import math
from bisect import bisect_right
from dataclasses import dataclass

from pyscipopt import Model, Variable, quicksum

from .base_optimizer import BaseCoolingOptimizer
from .cooling_milp import cooling_capacity_W
from .stochastic_cooling_milp import StochasticCoolingConfig

logger = logging.getLogger(__name__)


@dataclass
class SCIPCoolingModel:
    """SCIP problem and its scenario-indexed variables."""

    problem: Model
    temperature_K: dict[tuple[int, int], Variable]
    completed: dict[tuple[int, int], Variable]
    cooling_on: dict[tuple[int, int], Variable]
    capacity_kW: dict[tuple[int, int], Variable]
    power_kW: dict[tuple[int, int], Variable]
    weights: dict[tuple[int, int, int], Variable]
    segments: dict[tuple[int, int, int], Variable]


@dataclass(frozen=True)
class SCIPCoolingResult:
    """Solver outcome; trajectories are present only for accepted solutions."""

    status: str
    accepted: bool
    objective_EUR: float | None
    dual_bound_EUR: float | None
    relative_gap: float | None
    temperature_K: list[list[float]] | None
    cooling_on: list[list[int]] | None
    completed: list[list[int]] | None
    power_kW: list[list[float]] | None
    warm_start_submitted: bool


class SCIPStochasticCoolingOptimizer(BaseCoolingOptimizer[SCIPCoolingModel]):
    """Build and solve the existing stochastic formulation directly in SCIP."""

    def __init__(
        self,
        config: StochasticCoolingConfig,
        *,
        time_limit_s: float | None = None,
        relative_gap: float = 0.05,
        use_heuristic_start: bool = True,
    ) -> None:
        """Configure the model, solver limit, gap threshold, and optional start."""
        if time_limit_s is not None and (not math.isfinite(time_limit_s) or time_limit_s <= 0):
            raise ValueError("Solver time limit must be finite and positive.")
        if not math.isfinite(relative_gap) or not 0 <= relative_gap <= 1:
            raise ValueError("Relative gap must be finite and between zero and one.")
        self.config = config
        self.time_limit_s = time_limit_s
        self.relative_gap = relative_gap
        self.use_heuristic_start = use_heuristic_start

    def build(self) -> SCIPCoolingModel:
        """Construct a native SCIP model with SOS2 or CC capacity interpolation."""
        config = self.config
        physical = config.physical
        n = len(physical.interval_durations_s)
        scenario_count = len(config.probabilities)
        points = physical.temperature_breakpoints_K
        capacities = [cooling_capacity_W(point) / 1000 for point in points]
        low, high = points[0], points[-1]
        qmin, qmax = capacities[0], capacities[-1]
        mass = physical.tank_volume_m3 * physical.beer_density_kg_per_m3 * physical.beer_heat_capacity_J_per_kg_K
        ambient = physical.ambient_temperatures_K or [0.0] * n
        problem = Model("stochastic_cooling")
        problem.hideOutput()

        # Create scenario-indexed decision variables.
        temperature: dict[tuple[int, int], Variable] = {}
        completed: dict[tuple[int, int], Variable] = {}
        cooling: dict[tuple[int, int], Variable] = {}
        capacity: dict[tuple[int, int], Variable] = {}
        power: dict[tuple[int, int], Variable] = {}
        weights: dict[tuple[int, int, int], Variable] = {}
        segments: dict[tuple[int, int, int], Variable] = {}

        for s in range(scenario_count):
            for t in range(n + 1):
                temperature[s, t] = problem.addVar(f"T_{s}_{t}", lb=low, ub=high)
                completed[s, t] = problem.addVar(f"done_{s}_{t}", vtype="B")
            for t in range(n):
                cooling[s, t] = problem.addVar(f"on_{s}_{t}", vtype="B")
                capacity[s, t] = problem.addVar(f"capacity_{s}_{t}", lb=qmin, ub=qmax)
                power[s, t] = problem.addVar(f"power_{s}_{t}", lb=0, ub=qmax)
                for j in range(len(points)):
                    weights[s, t, j] = problem.addVar(f"lambda_{s}_{t}_{j}", lb=0, ub=1)
                if physical.piecewise_representation == "CC":
                    for j in range(len(points) - 1):
                        segments[s, t, j] = problem.addVar(f"segment_{s}_{t}_{j}", vtype="B")

        # Apply state, completion, and thermal constraints to each scenario.
        for s in range(scenario_count):
            problem.addCons(temperature[s, 0] == physical.initial_temperature_K)
            for t in range(n + 1):
                temp, done = temperature[s, t], completed[s, t]
                if config.deadline_state is None:
                    problem.addCons(done == 0)
                else:
                    target = physical.target_temperature_K
                    upper = target + physical.target_temperature_tolerance_K
                    problem.addCons(temp <= high + (upper - high) * done)
                    problem.addCons(temp >= upper - (upper - target) * done)
            for t in range(n):
                temp, done = temperature[s, t], completed[s, t]
                action, q, v = cooling[s, t], capacity[s, t], power[s, t]
                lambdas = [weights[s, t, j] for j in range(len(points))]
                problem.addCons(quicksum(lambdas) == 1)
                problem.addCons(temp == quicksum(points[j] * lambdas[j] for j in range(len(points))))
                problem.addCons(q == quicksum(capacities[j] * lambdas[j] for j in range(len(points))))
                if physical.piecewise_representation == "SOS2":
                    problem.addConsSOS2(lambdas, weights=points)
                else:
                    interval_segments = [segments[s, t, j] for j in range(len(points) - 1)]
                    problem.addCons(quicksum(interval_segments) == 1)
                    for j, weight in enumerate(lambdas):
                        adjacent = []
                        if j > 0:
                            adjacent.append(interval_segments[j - 1])
                        if j < len(interval_segments):
                            adjacent.append(interval_segments[j])
                        problem.addCons(weight <= quicksum(adjacent))

                # Couple cooling power to the on/off decision and interpolated capacity.
                problem.addCons(v <= qmax * action)
                problem.addCons(v >= qmin * action)
                problem.addCons(v <= q - qmin * (1 - action))
                problem.addCons(v >= q - qmax * (1 - action))
                problem.addCons(action <= 1 - done)
                problem.addCons(completed[s, t + 1] >= done)
                duration = physical.interval_durations_s[t]
                delta = temperature[s, t + 1] - temp
                residual = delta - duration / mass * (
                    physical.heat_transfer_UA_W_per_K * (ambient[t] - temp) - 1000 * v
                )

                # Relax the heat balance after completion; otherwise enforce the thermal model.
                bound = high - low + duration / mass * (
                    physical.heat_transfer_UA_W_per_K * max(abs(ambient[t] - low), abs(ambient[t] - high))
                    + 1000 * qmax
                )
                problem.addCons(residual <= bound * done)
                problem.addCons(residual >= -bound * done)
                problem.addCons(delta <= (high - low) * (1 - done))
                problem.addCons(delta >= -(high - low) * (1 - done))
                if s and t < config.first_stage_intervals:
                    # First-stage decisions must be identical across scenarios.
                    problem.addCons(action == cooling[0, t])
            if config.deadline_state is None:
                problem.addCons(temperature[s, n] <= physical.target_temperature_K)
            else:
                problem.addCons(completed[s, config.deadline_state] == 1)

        # Minimize expected energy cost across scenarios.
        problem.setObjective(quicksum(
            config.probabilities[s] * config.prices_EUR_per_kWh[s][t] * power[s, t]
            * physical.interval_durations_s[t] / (physical.eer * 3600)
            for s in range(scenario_count) for t in range(n)
        ), "minimize")
        problem.setRealParam("limits/gap", self.relative_gap)
        if self.time_limit_s is not None:
            problem.setRealParam("limits/time", self.time_limit_s)
        return SCIPCoolingModel(problem, temperature, completed, cooling, capacity, power, weights, segments)

    def add_heuristic_start(self, model: SCIPCoolingModel) -> bool:
        """Submit a greedy full trajectory only after SCIP verifies feasibility."""
        config = self.config
        physical = config.physical
        points = physical.temperature_breakpoints_K
        capacities = [cooling_capacity_W(point) / 1000 for point in points]
        ambient = physical.ambient_temperatures_K or [0.0] * len(physical.interval_durations_s)
        mass = physical.tank_volume_m3 * physical.beer_density_kg_per_m3 * physical.beer_heat_capacity_J_per_kg_K
        problem = model.problem
        solution = problem.createSol()
        n = len(physical.interval_durations_s)

        # Build a greedy trajectory independently for each scenario.
        for s in range(len(config.probabilities)):
            temp = physical.initial_temperature_K
            upper = physical.target_temperature_K + physical.target_temperature_tolerance_K
            done = config.deadline_state is not None and temp <= upper
            for t in range(n):
                if not points[0] <= temp <= points[-1]:
                    problem.freeSol(solution)
                    logger.info("Greedy warm-start trajectory exceeded the temperature bounds.")
                    return False

                # Interpolate cooling capacity between adjacent temperature breakpoints.
                j = min(max(bisect_right(points, temp) - 1, 0), len(points) - 2)
                fraction = (temp - points[j]) / (points[j + 1] - points[j])
                q = capacities[j] + fraction * (capacities[j + 1] - capacities[j])
                duration = physical.interval_durations_s[t]
                off_temp = temp + ( duration / mass ) * physical.heat_transfer_UA_W_per_K * (ambient[t] - temp)
                on_temp = off_temp - ( duration / mass ) * 1000 * q
                minimum = physical.target_temperature_K if config.deadline_state is not None else points[0]
                action = int(not done and on_temp >= minimum)
                next_temp = temp if done else (on_temp if action else off_temp)
                problem.setSolVal(solution, model.temperature_K[s, t], temp)
                problem.setSolVal(solution, model.completed[s, t], int(done))
                problem.setSolVal(solution, model.cooling_on[s, t], action)
                problem.setSolVal(solution, model.capacity_kW[s, t], q)
                problem.setSolVal(solution, model.power_kW[s, t], action * q)
                problem.setSolVal(solution, model.weights[s, t, j], 1 - fraction)
                problem.setSolVal(solution, model.weights[s, t, j + 1], fraction)
                if model.segments:
                    problem.setSolVal(solution, model.segments[s, t, j], 1)
                temp = next_temp
                done = done or (config.deadline_state is not None and temp <= upper)
            problem.setSolVal(solution, model.temperature_K[s, n], temp)
            problem.setSolVal(solution, model.completed[s, n], int(done))

        # SCIP accepts the start only if it satisfies the complete model.
        if not problem.checkSol(solution, printreason=False, completely=True, original=True):
            problem.freeSol(solution)
            logger.info("Greedy warm-start trajectory is infeasible; solving without it.")
            return False
        stored = bool(problem.addSol(solution))
        if not stored:
            logger.info("SCIP did not retain the feasible warm-start trajectory.")
        return stored

    def solve(self, model: SCIPCoolingModel) -> SCIPCoolingResult:
        """Accept only a feasible incumbent with a proven configured gap."""
        problem = model.problem
        warm_start = self.add_heuristic_start(model) if self.use_heuristic_start else False
        problem.optimize()
        status = problem.getStatus()
        solution = problem.getBestSol()
        dual_bound = problem.getDualbound()
        gap = problem.getGap()
        valid_bound = math.isfinite(dual_bound) and abs(dual_bound) < problem.infinity()
        valid_gap = math.isfinite(gap) and gap < problem.infinity()

        # Return trajectories only when the incumbent meets the configured gap.
        accepted = solution is not None and (
            status == "optimal" or (
                status in {"gaplimit", "timelimit", "nodelimit", "stallnodelimit", "totalnodelimit"}
                and valid_bound and valid_gap and gap <= self.relative_gap
            )
        )
        if not accepted:
            logger.warning("SCIP result not accepted: status=%s, gap=%s, incumbent=%s", status, gap, solution is not None)
            return SCIPCoolingResult(status, False, None, dual_bound if valid_bound else None,
                                     gap if valid_gap and solution is not None else None,
                                     None, None, None, None, warm_start)

        n = len(self.config.physical.interval_durations_s)
        scenarios = range(len(self.config.probabilities))
        temperatures = [[problem.getSolVal(solution, model.temperature_K[s, t]) for t in range(n + 1)] for s in scenarios]
        actions = [[round(problem.getSolVal(solution, model.cooling_on[s, t])) for t in range(n)] for s in scenarios]
        completions = [[round(problem.getSolVal(solution, model.completed[s, t])) for t in range(n + 1)] for s in scenarios]
        powers = [[problem.getSolVal(solution, model.power_kW[s, t]) for t in range(n)] for s in scenarios]
        return SCIPCoolingResult(
            status, True, problem.getSolObjVal(solution), dual_bound if valid_bound else None,
            gap if valid_gap else None, temperatures, actions, completions, powers, warm_start,
        )
