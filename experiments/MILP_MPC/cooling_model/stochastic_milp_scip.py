"""Native SCIP implementation of the two-stage stochastic cooling MILP."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypedDict

from eta_utility import get_logger
from pyscipopt import Model, Variable, quicksum

from .base_optimizer import BaseCoolingOptimizer
from .milp import cooling_capacity_W
from .scip_diagnostics import SCIPDiagnostics
from .stochastic_milp import StochasticCoolingConfig

logger = get_logger().getChild(__name__)


class _ThermalInputs(TypedDict):
    points: Sequence[float]
    capacities: Sequence[float]
    durations_s: Sequence[float]
    ambient_temperatures_K: Sequence[float]
    heat_transfer_UA_W_per_K: float
    thermal_mass_J_per_K: float


def _interpolate_capacity(
    temperature: float, points: Sequence[float], capacities: Sequence[float]
) -> tuple[int, float, float]:
    """Return the active breakpoint segment, interpolation fraction, and capacity."""
    segment = min(max(bisect_right(points, temperature) - 1, 0), len(points) - 2)
    fraction = (temperature - points[segment]) / (points[segment + 1] - points[segment])
    capacity = capacities[segment] + fraction * (capacities[segment + 1] - capacities[segment])
    return segment, fraction, capacity


def _next_temperature(
    temperature: float,
    interval: int,
    cooling_on: bool,
    *,
    points: Sequence[float],
    capacities: Sequence[float],
    durations_s: Sequence[float],
    ambient_temperatures_K: Sequence[float],
    heat_transfer_UA_W_per_K: float,
    thermal_mass_J_per_K: float,
) -> float:
    """Simulate one full-capacity cooling decision."""
    _, _, capacity_kW = _interpolate_capacity(temperature, points, capacities)
    heat_flow_W = heat_transfer_UA_W_per_K * (ambient_temperatures_K[interval] - temperature)
    cooling_power_W = 1000 * capacity_kW if cooling_on else 0.0
    return temperature + durations_s[interval] / thermal_mass_J_per_K * (heat_flow_W - cooling_power_W)


def _greedy_cooling_count(
    initial_temperature: float,
    start_interval: int,
    end_interval: int,
    target_temperature: float,
    *,
    points: Sequence[float],
    capacities: Sequence[float],
    durations_s: Sequence[float],
    ambient_temperatures_K: Sequence[float],
    heat_transfer_UA_W_per_K: float,
    thermal_mass_J_per_K: float,
) -> int:
    """Count greedy cooling intervals needed to reach a stage target."""
    temperature = initial_temperature
    cooling_count = 0
    for interval in range(start_interval, end_interval):
        if temperature <= target_temperature:
            break
        cooled_temperature = _next_temperature(
            temperature,
            interval,
            True,
            points=points,
            capacities=capacities,
            durations_s=durations_s,
            ambient_temperatures_K=ambient_temperatures_K,
            heat_transfer_UA_W_per_K=heat_transfer_UA_W_per_K,
            thermal_mass_J_per_K=thermal_mass_J_per_K,
        )
        cooling_on = cooled_temperature >= points[0]
        if cooling_on:
            cooling_count += 1
            temperature = cooled_temperature
        else:
            temperature = _next_temperature(
                temperature, interval, False, points=points, capacities=capacities,
                durations_s=durations_s, ambient_temperatures_K=ambient_temperatures_K,
                heat_transfer_UA_W_per_K=heat_transfer_UA_W_per_K,
                thermal_mass_J_per_K=thermal_mass_J_per_K,
            )
    return cooling_count


def _select_cheap_intervals(
    start: int, end: int, cooling_count: int, prices: Sequence[float], durations: Sequence[float]
) -> set[int]:
    """Choose the estimated cooling count plus one, ranked by price times duration."""
    count = min(max(0, end - start), cooling_count + int(cooling_count > 0))
    ordered = sorted(range(start, end), key=lambda t: (prices[t] * durations[t], t))
    return set(ordered[:count])


def _warm_start_intervals(
    config: StochasticCoolingConfig,
    *,
    points: Sequence[float],
    capacities: Sequence[float],
    durations_s: Sequence[float],
    ambient_temperatures_K: Sequence[float],
    heat_transfer_UA_W_per_K: float,
    thermal_mass_J_per_K: float,
) -> tuple[set[int], list[set[int]]]:
    """Estimate and select shared first-stage and scenario-specific recourse intervals."""
    first_stage = config.first_stage_intervals
    last_witness = len(durations_s) if config.deadline_state is None else config.deadline_state
    physical = config.physical
    target = physical.target_temperature_K
    if config.deadline_state is not None:
        target += physical.target_temperature_tolerance_K
    intermediate_target = physical.initial_temperature_K + (
        sum(durations_s[:first_stage]) / sum(durations_s)
    ) * (target - physical.initial_temperature_K)
    dynamics: _ThermalInputs = {
        "points": points,
        "capacities": capacities,
        "durations_s": durations_s,
        "ambient_temperatures_K": ambient_temperatures_K,
        "heat_transfer_UA_W_per_K": heat_transfer_UA_W_per_K,
        "thermal_mass_J_per_K": thermal_mass_J_per_K,
    }

    count = _greedy_cooling_count(
        physical.initial_temperature_K, 0, first_stage, intermediate_target, **dynamics
    )
    expected_prices = [
        sum(
            config.probabilities[s] * config.prices_EUR_per_kWh[s][t]
            for s in range(len(config.probabilities))
        )
        for t in range(first_stage)
    ]
    shared = _select_cheap_intervals(0, first_stage, count, expected_prices, durations_s)
    temperature = physical.initial_temperature_K
    for interval in range(first_stage):
        temperature = _next_temperature(temperature, interval, interval in shared, **dynamics)

    recourse = []
    for prices in config.prices_EUR_per_kWh:
        count = _greedy_cooling_count(temperature, first_stage, last_witness, target, **dynamics)
        recourse.append(_select_cheap_intervals(first_stage, last_witness, count, prices, durations_s))
    return shared, recourse


@dataclass
class SCIPCoolingModel:
    """SCIP problem and scenario/time variable maps, including shared-variable aliases."""

    problem: Model
    temperature_K: dict[tuple[int, int], Variable]
    witness: dict[tuple[int, int], Variable]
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
    witness_state: list[int] | None
    power_kW: list[list[float]] | None
    warm_start_submitted: bool


def validate_solver_settings(relative_gap: float, solution_acceptance_criteria: str) -> None:
    """Validate the SCIP stopping gap and solution acceptance policy."""
    if (
        not isinstance(relative_gap, (int, float))
        or isinstance(relative_gap, bool)
        or not math.isfinite(relative_gap)
        or not 0 <= relative_gap <= 1
    ):
        raise ValueError("relative_gap must be finite and between zero and one.")
    if solution_acceptance_criteria not in ("warm_start_retained", "relative_gap"):
        raise ValueError(
            "solution_acceptance_criteria must be 'warm_start_retained' or 'relative_gap'."
        )


class SCIPStochasticCoolingOptimizer(BaseCoolingOptimizer[SCIPCoolingModel]):
    """Build and solve the stochastic witness formulation directly in SCIP."""

    def __init__(
        self,
        config: StochasticCoolingConfig,
        *,
        time_limit_s: float | None = None,
        relative_gap: float = 0.05,
        solution_acceptance_criteria: str = "relative_gap",
        use_heuristic_start: bool = True,
        save_diagnostics: bool = False,
        previous_actions: Sequence[Sequence[int | None]] | None = None,
    ) -> None:
        """Configure the model, solver limit, gap threshold, and optional start.

        ``previous_actions[s][t]`` optionally holds an earlier plan's cooling decision
        (``None`` if unknown) and is tried as the warm start before the heuristic one.
        """

        if time_limit_s is not None and (not math.isfinite(time_limit_s) or time_limit_s <= 0):
            raise ValueError("Solver time limit must be finite and positive.")
        validate_solver_settings(relative_gap, solution_acceptance_criteria)
        if not isinstance(save_diagnostics, bool):
            raise ValueError("save_diagnostics must be a boolean.")
        if any(not math.isfinite(price) or price < 0 for prices in config.prices_EUR_per_kWh for price in prices):
            raise ValueError("Scenario prices must be finite and nonnegative.")

        self.config = config
        self.time_limit_s = time_limit_s
        self.relative_gap = relative_gap
        self.solution_acceptance_criteria = solution_acceptance_criteria
        self.use_heuristic_start = use_heuristic_start
        self.save_diagnostics = save_diagnostics
        self.previous_actions = previous_actions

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

        # Alias shared-stage variables by scenario while creating only one SCIP variable.
        temperature: dict[tuple[int, int], Variable] = {}
        witness: dict[tuple[int, int], Variable] = {}
        cooling: dict[tuple[int, int], Variable] = {}
        capacity: dict[tuple[int, int], Variable] = {}
        power: dict[tuple[int, int], Variable] = {}
        weights: dict[tuple[int, int, int], Variable] = {}
        segments: dict[tuple[int, int, int], Variable] = {}
        first_stage = config.first_stage_intervals
        last_witness = n if config.deadline_state is None else config.deadline_state
        bound = physical.target_temperature_K
        if config.deadline_state is not None:
            bound += physical.target_temperature_tolerance_K

        for t in range(n + 1):
            if t <= first_stage:
                shared_temperature = problem.addVar(f"T_shared_{t}", lb=low, ub=high)
                for s in range(scenario_count):
                    temperature[s, t] = shared_temperature
            else:
                for s in range(scenario_count):
                    temperature[s, t] = problem.addVar(f"T_{s}_{t}", lb=low, ub=high)

        for t in range(last_witness + 1):
            if t <= first_stage:
                shared_witness = problem.addVar(f"witness_shared_{t}", vtype="B")
                for s in range(scenario_count):
                    witness[s, t] = shared_witness
            else:
                for s in range(scenario_count):
                    witness[s, t] = problem.addVar(f"witness_{s}_{t}", vtype="B")

        for t in range(n):
            scenario_indices = range(1) if t < first_stage else range(scenario_count)
            for s in scenario_indices:
                suffix = f"shared_{t}" if t < first_stage else f"{s}_{t}"
                action = problem.addVar(f"on_{suffix}", vtype="B")
                capacity_var = problem.addVar(f"capacity_{suffix}", lb=qmin, ub=qmax)
                power_var = problem.addVar(f"power_{suffix}", lb=0, ub=qmax)
                interval_weights = [
                    problem.addVar(f"lambda_{suffix}_{j}", lb=0, ub=1)
                    for j in range(len(points))
                ]
                interval_segments = []
                if physical.piecewise_representation == "CC":
                    interval_segments = [
                        problem.addVar(f"segment_{suffix}_{j}", vtype="B")
                        for j in range(len(points) - 1)
                    ]
                aliases = range(scenario_count) if t < first_stage else (s,)
                for scenario in aliases:
                    cooling[scenario, t] = action
                    capacity[scenario, t] = capacity_var
                    power[scenario, t] = power_var
                    for j, weight in enumerate(interval_weights):
                        weights[scenario, t, j] = weight
                    for j, segment in enumerate(interval_segments):
                        segments[scenario, t, j] = segment

        # One initial state and one set of witness conditions per scenario.
        problem.addCons(temperature[0, 0] == physical.initial_temperature_K)
        for s in range(scenario_count):
            problem.addCons(quicksum(witness[s, t] for t in range(last_witness + 1)) == 1)
            for t in range(first_stage + 1, last_witness + 1):
                selected = witness[s, t]
                problem.addCons(temperature[s, t] <= bound + (high - bound) * (1 - selected))
        for t in range(min(first_stage, last_witness) + 1):
            selected = witness[0, t]
            problem.addCons(temperature[0, t] <= bound + (high - bound) * (1 - selected))

        # Shared intervals need one interpolation and dynamics system; recourse is scenario-specific.
        for t in range(n):
            scenario_indices = range(1) if t < first_stage else range(scenario_count)
            for s in scenario_indices:
                temp = temperature[s, t]
                action, q, v = cooling[s, t], capacity[s, t], power[s, t]
                lambdas = [weights[s, t, j] for j in range(len(points))]
                problem.addCons(quicksum(lambdas) == 1)
                problem.addCons(temp == quicksum(points[j] * lambdas[j] for j in range(len(points))))
                problem.addCons(q == quicksum(capacities[j] * lambdas[j] for j in range(len(points))))

                # Enforce piecewise linear representation of the cooling capacity.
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
                duration = physical.interval_durations_s[t]
                delta = temperature[s, t + 1] - temp
                problem.addCons(delta == duration / mass * (
                    physical.heat_transfer_UA_W_per_K * (ambient[t] - temp) - 1000 * v
                ))

        # Minimize expected energy cost across scenarios.
        problem.setObjective(quicksum(
            config.probabilities[s] * config.prices_EUR_per_kWh[s][t] * power[s, t]
            * physical.interval_durations_s[t] / (physical.eer * 3600)
            for s in range(scenario_count) for t in range(n)
        ), "minimize")
        problem.setRealParam("limits/gap", self.relative_gap)
        if self.time_limit_s is not None:
            problem.setRealParam("limits/time", self.time_limit_s)
        return SCIPCoolingModel(problem, temperature, witness, cooling, capacity, power, weights, segments)

    def add_heuristic_start(
        self,
        model: SCIPCoolingModel,
        diagnostics: SCIPDiagnostics | None = None,
        previous_actions: Sequence[Sequence[int | None]] | None = None,
    ) -> bool:
        """Submit a warm-start trajectory after SCIP verifies feasibility.

        Decisions come from ``previous_actions`` where known, else from the price-aware
        heuristic. If the previous-plan candidate is infeasible, the heuristic alone is retried.
        """
        config = self.config
        physical = config.physical
        points = physical.temperature_breakpoints_K
        capacities = [cooling_capacity_W(point) / 1000 for point in points]
        ambient = physical.ambient_temperatures_K or [0.0] * len(physical.interval_durations_s)
        durations = physical.interval_durations_s
        mass = physical.tank_volume_m3 * physical.beer_density_kg_per_m3 * physical.beer_heat_capacity_J_per_kg_K
        problem = model.problem
        solution = problem.createSol()

        n = len(durations)
        first_stage = config.first_stage_intervals
        last_witness = n if config.deadline_state is None else config.deadline_state
        final_target = (
            physical.target_temperature_K
            if config.deadline_state is None
            else physical.target_temperature_K + physical.target_temperature_tolerance_K
        )
        model_arguments: _ThermalInputs = {
            "points": points,
            "capacities": capacities,
            "durations_s": durations,
            "ambient_temperatures_K": ambient,
            "heat_transfer_UA_W_per_K": physical.heat_transfer_UA_W_per_K,
            "thermal_mass_J_per_K": mass,
        }
        first_stage_cooling, scenario_cooling = _warm_start_intervals(config, **model_arguments)
        target_stage_end = last_witness

        # Create complete scenario trajectories from the selected low-price intervals.
        for scenario in range(len(config.probabilities)):
            temperature = physical.initial_temperature_K
            scenario_intervals = scenario_cooling[scenario]
            for interval in range(n):
                segment, fraction, capacity = _interpolate_capacity(temperature, points, capacities)
                cooling_on = interval in first_stage_cooling if interval < first_stage else interval in scenario_intervals
                # Shared first-stage decisions must be identical across scenarios.
                source = 0 if interval < first_stage else scenario
                if previous_actions is not None and previous_actions[source][interval] is not None:
                    cooling_on = bool(previous_actions[source][interval])

                if interval >= target_stage_end:
                    off_temperature = _next_temperature(
                        temperature, interval, False, **model_arguments
                    )
                    on_temperature = _next_temperature(
                        temperature, interval, True, **model_arguments
                    )
                    cooling_on = off_temperature > points[-1] and on_temperature >= points[0]

                problem.setSolVal(solution, model.temperature_K[scenario, interval], temperature)
                problem.setSolVal(solution, model.cooling_on[scenario, interval], int(cooling_on))
                problem.setSolVal(solution, model.capacity_kW[scenario, interval], capacity)
                problem.setSolVal(
                    solution,
                    model.power_kW[scenario, interval],
                    capacity if cooling_on else 0.0,
                )
                for point_index in range(len(points)):
                    problem.setSolVal(solution, model.weights[scenario, interval, point_index], 0.0)
                problem.setSolVal(solution, model.weights[scenario, interval, segment], 1 - fraction)
                problem.setSolVal(solution, model.weights[scenario, interval, segment + 1], fraction)
                if model.segments:
                    for segment_index in range(len(points) - 1):
                        problem.setSolVal(
                            solution, model.segments[scenario, interval, segment_index], 0.0
                        )
                    problem.setSolVal(solution, model.segments[scenario, interval, segment], 1.0)

                temperature = _next_temperature(
                    temperature, interval, cooling_on, **model_arguments
                )
            problem.setSolVal(solution, model.temperature_K[scenario, n], temperature)

            witness_temperatures = [
                problem.getSolVal(solution, model.temperature_K[scenario, state])
                for state in range(last_witness + 1)
            ]
            qualifying_states = [
                state for state, value in enumerate(witness_temperatures) if value <= final_target
            ]
            witness_state = (
                qualifying_states[0]
                if qualifying_states
                else min(range(last_witness + 1), key=witness_temperatures.__getitem__)
            )
            for state in range(last_witness + 1):
                problem.setSolVal(
                    solution, model.witness[scenario, state], float(state == witness_state)
                )

        # SCIP accepts the start only if it satisfies the complete model.
        problem.hideOutput(quiet=False)
        try:
            feasible = problem.checkSol(solution, printreason=True, completely=True, original=True)
        finally:
            problem.hideOutput()
        candidate = diagnostics.trajectory(model, solution) if diagnostics else None
        if not feasible:
            problem.freeSol(solution)
            if diagnostics is not None and candidate is not None:
                diagnostics.write_trajectory("warm_start", candidate, "Warm start: rejected (infeasible)")
                diagnostics.write_status("warm_start", {"feasible": False, "retained": False})
            if previous_actions is not None:
                logger.warning("SCIP rejected the previous-plan warm start; computing a new heuristic warm start.")
                return self.add_heuristic_start(model, diagnostics)
            logger.warning("SCIP rejected the price-aware warm start; candidate constraint violations are printed above.")
            return False

        stored = bool(problem.addSol(solution))
        if diagnostics is not None and candidate is not None:
            label = "accepted and retained" if stored else "feasible but not retained"
            diagnostics.write_trajectory("warm_start", candidate, f"Warm start: {label}")
            diagnostics.write_status("warm_start", {"feasible": True, "retained": stored})
        if stored:
            logger.info("SCIP retained the feasible warm-start trajectory.")
        else:
            logger.warning("SCIP did not retain the feasible warm-start trajectory.")

        return stored

    def solve(self, model: SCIPCoolingModel) -> SCIPCoolingResult:
        """Accept an incumbent according to the configured solution policy."""
        problem = model.problem
        diagnostics = SCIPDiagnostics(self.config) if self.save_diagnostics else None
        if diagnostics is not None:
            logger.info("Saving SCIP diagnostics to %s", diagnostics.path)
            diagnostics.write_inputs()
            log_path = diagnostics.path / "scip.log"
            problem.setLogfile(str(log_path))
            if not log_path.is_file():
                problem.setLogfile(None)
                raise OSError(f"SCIP could not create its diagnostic log at {log_path}.")
        try:
            warm_start = (
                self.add_heuristic_start(model, diagnostics, self.previous_actions)
                if self.use_heuristic_start else False
            )
            if diagnostics is not None and not self.use_heuristic_start:
                diagnostics.write_status("warm_start", {"generated": False})
            problem.optimize()
        finally:
            if diagnostics is not None:
                problem.setLogfile(None)

        status = problem.getStatus()
        solution = problem.getBestSol()
        dual_bound = problem.getDualbound()
        gap = problem.getGap()
        valid_bound = math.isfinite(dual_bound) and abs(dual_bound) < problem.infinity()
        valid_gap = math.isfinite(gap) and gap < problem.infinity()

        # The warm-start policy requires a retained candidate and a normal solver outcome.
        limit_statuses = {"gaplimit", "timelimit", "nodelimit", "stallnodelimit", "totalnodelimit"}
        if self.solution_acceptance_criteria == "warm_start_retained":
            # An optimal solution never depends on the warm start; limit stops need a retained start.
            accepted = solution is not None and (
                status == "optimal" or (warm_start and status in limit_statuses)
            )
        else:
            # acceptance_criteria: "relative_gap"
            accepted = solution is not None and (
                status == "optimal" or (
                    status in limit_statuses and valid_bound and valid_gap and gap <= self.relative_gap
                )
            )

        if diagnostics is not None:
            diagnostics.write_status("solve", {
                "status": status,
                "accepted": accepted,
                "incumbent_available": solution is not None,
                "dual_bound_EUR": dual_bound if valid_bound else None,
                "relative_gap": gap if valid_gap and solution is not None else None,
                "solution_acceptance_criteria": self.solution_acceptance_criteria,
                "solver_relative_gap": self.relative_gap,
            })
            if solution is not None:
                candidate = diagnostics.trajectory(model, solution)
                diagnostics.write_trajectory(
                    f"{'accepted' if accepted else 'unaccepted'}_{'optimal_solution' if status == 'optimal' else 'incumbent_solution'}",
                    candidate,
                    f"Feasible incumbent: {'accepted' if accepted else 'not accepted'} (status={status}, gap={gap:.4g})",
                )

        if not accepted:
            logger.warning(
                "SCIP result not accepted: status=%s, gap=%s, incumbent=%s, criteria=%s, warm_start_retained=%s",
                status, gap, solution is not None, self.solution_acceptance_criteria, warm_start,
            )
            return SCIPCoolingResult(status, False, None, dual_bound if valid_bound else None,
                                     gap if valid_gap and solution is not None else None,
                                     None, None, None, None, warm_start)
        logger.info("SCIP result accepted: status=%s, gap=%s, incumbent=%s, criteria=%s, warm_start_retained=%s",
                    status, gap, solution is not None, self.solution_acceptance_criteria, warm_start)

        n = len(self.config.physical.interval_durations_s)
        scenarios = range(len(self.config.probabilities))
        temperatures = [[problem.getSolVal(solution, model.temperature_K[s, t]) for t in range(n + 1)] for s in scenarios]
        actions = [[round(problem.getSolVal(solution, model.cooling_on[s, t])) for t in range(n)] for s in scenarios]
        last_witness = n if self.config.deadline_state is None else self.config.deadline_state
        witnesses = [
            next(t for t in range(last_witness + 1) if problem.getSolVal(solution, model.witness[s, t]) > 0.5)
            for s in scenarios
        ]
        powers = [[problem.getSolVal(solution, model.power_kW[s, t]) for t in range(n)] for s in scenarios]

        return SCIPCoolingResult(
            status, True, problem.getSolObjVal(solution), dual_bound if valid_bound else None,
            gap if valid_gap else None, temperatures, actions, witnesses, powers, warm_start,
        )
