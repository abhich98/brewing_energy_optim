"""Two-stage cooling MILP with scenario-specific recourse."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pyomo.environ import (
    Binary, ConcreteModel, Constraint, Expression, Objective, Piecewise,
    RangeSet, Var, minimize,
)

from .base_optimizer import BaseCoolingOptimizer
from .milp import CoolingConfig, cooling_capacity_W, solve_model


@dataclass(frozen=True)
class StochasticCoolingConfig:
    """Describe aligned scenarios and the applicable hard temperature bound."""

    physical: CoolingConfig
    prices_EUR_per_kWh: list[list[float]]
    probabilities: list[float]
    first_stage_intervals: int
    deadline_state: int | None = None

    def __post_init__(self) -> None:
        """Validate scenario alignment, probabilities, and terminal requirements."""
        n = len(self.physical.prices_EUR_per_kWh)
        if not self.physical.interval_durations_s:
            raise ValueError("Explicit interval durations are required.")
        if not self.prices_EUR_per_kWh or len(self.prices_EUR_per_kWh) != len(self.probabilities):
            raise ValueError("Each price scenario must have one probability.")
        if any(len(prices) != n for prices in self.prices_EUR_per_kWh):
            raise ValueError("Every price scenario must cover every interval.")

        numbers = [
            *self.probabilities,
            *(price for prices in self.prices_EUR_per_kWh for price in prices),
        ]
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError("Scenario inputs must be finite.")
        if any(p < 0 for p in self.probabilities) or not math.isclose(
            sum(self.probabilities), 1.0, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError("Scenario probabilities must be nonnegative and sum to one.")
        if isinstance(self.first_stage_intervals, bool) or not isinstance(
            self.first_stage_intervals, int
        ) or not 0 <= self.first_stage_intervals <= n:
            raise ValueError("First-stage boundary must be an interval boundary.")

        for scenario, prices in enumerate(self.prices_EUR_per_kWh[1:], start=1):
            for interval in range(self.first_stage_intervals):
                if prices[interval] != self.prices_EUR_per_kWh[0][interval]:
                    raise ValueError(
                        f"First-stage prices must match across scenarios: "
                        f"scenario {scenario}, interval {interval}."
                    )

        if self.deadline_state is not None:
            if isinstance(self.deadline_state, bool) or not isinstance(self.deadline_state, int) or not (
                1 <= self.deadline_state <= n
            ):
                raise ValueError("Deadline must be an interval boundary within the horizon.")
            if not math.isfinite(self.physical.target_temperature_K + self.physical.target_temperature_tolerance_K):
                raise ValueError("Target temperature plus tolerance must be finite.")


class StochasticCoolingOptimizer(BaseCoolingOptimizer[ConcreteModel]):
    """Build the stochastic model without interacting with the FMU."""

    def __init__(self, config: StochasticCoolingConfig, time_limit_s: float | None = None) -> None:
        """Store model inputs and the solver time limit."""
        self.config = config
        self.time_limit_s = time_limit_s

    def build(self) -> ConcreteModel:
        """Construct scenario dynamics, non-anticipativity, and expected cost."""
        c = self.config
        p = c.physical
        n = len(p.prices_EUR_per_kWh)
        model = ConcreteModel()
        model.scenarios = RangeSet(0, len(c.probabilities) - 1)
        model.intervals = RangeSet(0, n - 1)
        model.states = RangeSet(0, n)
        low, high = p.temperature_breakpoints_K[0], p.temperature_breakpoints_K[-1]
        qmin, qmax = cooling_capacity_W(low) / 1000, cooling_capacity_W(high) / 1000
        mass = p.tank_volume_m3 * p.beer_density_kg_per_m3 * p.beer_heat_capacity_J_per_kg_K
        ambient = p.ambient_temperatures_K or [0.0] * n

        # Variables
        model.temperature_K = Var(model.scenarios, model.states, bounds=(low, high))
        model.completed = Var(model.scenarios, model.states, domain=Binary)
        model.cooling_on = Var(model.scenarios, model.intervals, domain=Binary)
        model.capacity_kW = Var(model.scenarios, model.intervals, bounds=(qmin, qmax))
        model.power_kW = Var(model.scenarios, model.intervals, bounds=(0, qmax))
        model.power_W = Expression(model.scenarios, model.intervals, rule=lambda m, s, t: 1000 * m.power_kW[s, t])

        # Constraints
        model.initial = Constraint(model.scenarios, rule=lambda m, s: m.temperature_K[s, 0] == p.initial_temperature_K)
        model.capacity_curve = Piecewise(
            model.scenarios, model.intervals, model.capacity_kW, model.temperature_K,
            pw_pts=p.temperature_breakpoints_K,
            f_rule=lambda _m, _s, _t, temp: cooling_capacity_W(temp) / 1000,
            pw_constr_type="EQ", pw_repn=p.piecewise_representation,
        )
        model.on_upper = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.power_kW[s, t] <= qmax * m.cooling_on[s, t])
        model.on_lower = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.power_kW[s, t] >= qmin * m.cooling_on[s, t])
        model.capacity_upper = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.power_kW[s, t] <= m.capacity_kW[s, t] - qmin * (1 - m.cooling_on[s, t]))
        model.capacity_lower = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.power_kW[s, t] >= m.capacity_kW[s, t] - qmax * (1 - m.cooling_on[s, t]))
        model.no_cooling_after_completion = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.cooling_on[s, t] <= 1 - m.completed[s, t])
        model.completion_monotonic = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.completed[s, t + 1] >= m.completed[s, t])
        if c.deadline_state is None:
            for s in model.scenarios:
                for t in model.states:
                    model.completed[s, t].fix(0)
        else:
            target = p.target_temperature_K
            upper = target + p.target_temperature_tolerance_K
            model.completed_temperature = Constraint(model.scenarios, model.states, rule=lambda m, s, t: m.temperature_K[s, t] <= high + (upper - high) * m.completed[s, t])
            model.incomplete_temperature = Constraint(model.scenarios, model.states, rule=lambda m, s, t: m.temperature_K[s, t] >= upper - (upper - target) * m.completed[s, t])

        def dynamic_residual(m, s, t):
            return m.temperature_K[s, t + 1] - m.temperature_K[s, t] - p.interval_durations_s[t] / mass * (
                p.heat_transfer_UA_W_per_K * (ambient[t] - m.temperature_K[s, t]) - 1000 * m.power_kW[s, t]
            )

        def dynamic_bound(t):
            return high - low + p.interval_durations_s[t] / mass * (
                p.heat_transfer_UA_W_per_K * max(abs(ambient[t] - low), abs(ambient[t] - high)) + 1000 * qmax
            )

        model.dynamics_upper = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: dynamic_residual(m, s, t) <= dynamic_bound(t) * m.completed[s, t])
        model.dynamics_lower = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: dynamic_residual(m, s, t) >= -dynamic_bound(t) * m.completed[s, t])
        model.frozen_upper = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.temperature_K[s, t + 1] - m.temperature_K[s, t] <= (high - low) * (1 - m.completed[s, t]))
        model.frozen_lower = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.temperature_K[s, t + 1] - m.temperature_K[s, t] >= -(high - low) * (1 - m.completed[s, t]))
        model.shared = Constraint(model.scenarios, model.intervals, rule=lambda m, s, t: m.cooling_on[s, t] == m.cooling_on[0, t] if s and t < c.first_stage_intervals else Constraint.Skip)
        if c.deadline_state is None:
            model.terminal = Constraint(model.scenarios, rule=lambda m, s: m.temperature_K[s, n] <= p.target_temperature_K)
        else:
            model.terminal = Constraint(model.scenarios, rule=lambda m, s: m.completed[s, c.deadline_state] == 1)

        # Objective
        model.cost = Objective(expr=sum(
            c.probabilities[s] * c.prices_EUR_per_kWh[s][t] * model.power_kW[s, t]
            * p.interval_durations_s[t] / (p.eer * 3600)
            for s in model.scenarios for t in model.intervals
        ), sense=minimize)
        
        return model

    def solve(self, model: ConcreteModel):
        """Solve using the existing proven-optimal deterministic solver policy."""
        return solve_model(model, self.config.physical.solver_name, time_limit_s=self.time_limit_s)
