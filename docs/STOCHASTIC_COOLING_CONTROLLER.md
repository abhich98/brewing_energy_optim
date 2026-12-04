# Stochastic cooling MPC controller

This document describes the closed-loop FMU controller implemented in
[`StocMILP_based_controller_GT.py`](../experiments/MILP_MPC/controller/StocMILP_based_controller_GT.py).
It builds the native SCIP model described in
[`STOCHASTIC_COOLING_MILP.md`](./STOCHASTIC_COOLING_MILP.md) and supplies
hourly synthetic price scenarios from the simulator described in
[`PRICE_FORECASTING.md`](./PRICE_FORECASTING.md). The controller executes only
the shared first-stage cooling actions; the optimizer's scenario-specific
recourse actions remain predictions.

## Run and configure

From the repository root:

```bash
uv run python experiments/MILP_MPC/run_stochastic_milp_mpc.py
```

The runner loads
[`stochastic_milp_mpc.json`](../experiments/MILP_MPC/config/stochastic_milp_mpc.json).
Set `paths.relpath_scenarios` to a directory containing both the configured
price and ambient-temperature CSVs. Set `agent_specific.price_file` to the
gross hourly price CSV; `environment_specific.ambient_file` selects the
ambient-temperature file. The example uses an absolute local path for the
scenario directory and should be changed for another machine.

Important controller options:

| Setting | Meaning |
|---|---|
| `scenario_time_begin`, `scenario_time_end` | Naive Europe/Berlin local timestamps defining the FMU episode. The duration must align with the environment sampling time. |
| `sampling_time` | Duration of one FMU environment step, in seconds. The controller refers to these as environment steps (`env_step`). |
| `interval_duration_s` | MPC planning interval duration. The controller currently requires 3600 seconds and aligns intervals to local clock hours. |
| `reoptimization_after` | Number of completed MPC intervals after which a suboptimal or failed solve is retried. Must be a positive integer. |
| `temperature_deviation_threshold_K` | Absolute deviation from the linearly interpolated prediction that triggers a new solve. |
| `target_temperature_offset_K` | Breakpoint sampling offset below the current intermediate milestone or final target. Must be finite and nonnegative. |
| `intermediate_target_power` | Positive finite exponent controlling how quickly the intermediate target curve approaches its endpoint. Defaults to `4`. |
| `solver` | Dictionary of optimizer settings; see below. |
| `price_scenario_simulator` | Scenario count, seed, error magnitude, jump settings, and negative-price policy; see the forecasting document. |
| `cooling_milp` | Physical tank properties and piecewise capacity settings, including `solver_name`. This `solver_name` is a shared model field and does not choose the native SCIP backend. |

Solver options live under `agent_specific.solver` and use the native
`SCIPStochasticCoolingOptimizer` parameter names:

| Option | Default | Meaning |
|---|---:|---|
| `time_limit_s` | 60 | Positive finite SCIP time limit in seconds. |
| `relative_gap` | 0.05 | SCIP stopping gap and, for the matching acceptance policy, the acceptance threshold. |
| `solution_acceptance_criteria` | `"relative_gap"` | `"relative_gap"` or `"warm_start_retained"`. |
| `save_diagnostics` | `false` | Save per-solve inputs, candidate/incumbent trajectories and SCIP log to a temporary directory. |
| `use_heuristic_start` | `true` | Generate a heuristic warm start and allow replay of the previous accepted plan. |

The previous flat solver options are not accepted; move them into `solver`.
Controller-only `previous_actions` are built from the previous plan and must
not be configured in JSON. Invalid and unknown solver options fail early.

## Price vintages and optimization horizon

The controller loads historical gross hourly prices once. It selects the
latest applicable 13:00 Europe/Berlin issue time at startup and refreshes the
synthetic scenario vintage at each later 13:00 issue. A vintage is reused
between issues, so repeated solves during the day use consistent scenario
paths. The simulator requires the historical price data to cover its complete
vintage, even if the configured FMU episode is shorter; missing price coverage
raises an error. See
[`PRICE_FORECASTING.md`](./PRICE_FORECASTING.md) for what the scenario
simulator does and its oracle-data limitation.

For local day D, an issue before 13:00 uses the prior day's vintage and its
optimization horizon extends through the end of D+2. From 13:00 onward, the
new vintage extends the horizon through the end of D+3. In both cases the
horizon is capped at the earlier FMU episode deadline or vintage end. These
horizons are derived for each solve rather than set by a fixed interval count.
The FMU uses naive local timestamps, so episodes that cross a daylight-saving
transition are rejected.

Each horizon is divided into intervals ending on local clock-hour boundaries.
The first interval can be partial; for example, a solve at 23:15 starts with a
45-minute interval. Planning uses the cached hourly price at each interval's
starting clock hour, including partial intervals. The environment's reported
cost instead uses the realized price at each FMU step endpoint, so predicted
and realized costs can differ at hour boundaries.

The first-stage length is recomputed at every solve. It includes intervals
whose start time is before the cached vintage's exclusive published/scenario
boundary, capped by the current horizon. The stochastic model shares first
stage actions across scenarios; only those shared actions are executed.
Scenario-specific recourse actions are recorded as predictions and are never
executed. If an accepted shared plan unexpectedly ends before a reoptimization
trigger, the controller raises an error rather than executing recourse.

## Solve triggers and fallback

The controller checks the target and prediction error at every environment
step:

- It solves initially, when the measured temperature differs from the
  interpolated shared-plan temperature by more than
  `temperature_deviation_threshold_K`, or when a new scenario vintage is
  issued.
- A solve is **optimal** only when its accepted SCIP result has status
  `optimal`. Accepted results stopped by `gaplimit`, `timelimit`, or another
  limit are **suboptimal**.
- Suboptimal results and solves with no accepted solution are retried after
  `reoptimization_after` completed clock-hour MPC intervals. An optimal solve
  is not retried on this timer, but still responds to deviation and new
  vintage triggers.
- A partial first interval counts as one completed interval. For example, with
  a solve at 23:15 and retry count 2, the retry is due at 01:00.
- When a solve is rejected, the controller applies cooling-on fallback until
  a retry or new-vintage trigger. The physical target always overrides the
  plan: when the measured temperature reaches it, cooling is switched off.

`solution_acceptance_criteria` controls which SCIP results can be used:

- `"relative_gap"` accepts a proven-optimal solution or a feasible incumbent
  that meets the configured relative-gap threshold at a supported solver
  limit.
- `"warm_start_retained"` accepts a proven-optimal solution, or a feasible
  incumbent after a supported solver limit when SCIP retained the warm start.
  The incumbent may have a larger or unavailable gap; it is no worse than the
  retained start for the model objective, but optimality is not established.

With `use_heuristic_start: true`, the optimizer creates a heuristic candidate
and the controller can also replay decisions from the previous accepted
scenario plan where interval endpoints align. SCIP independently checks
candidate feasibility and retention. A warm start is not a guarantee of
feasibility or improved solve time.

## Thermal prediction and milestone

At each solve, the latest measured ambient temperature is held constant over
the full optimization horizon and shared by every scenario. The FMU's actual
ambient temperature changes over time, so this simplification can cause
temperature prediction error. A reoptimization refreshes the measurement; it
does not forecast ambient temperature.

For a horizon ending before the episode deadline, the controller computes an
intermediate milestone from the original episode temperature and the
offset-adjusted target using a power curve. If `f` is the horizon endpoint's
fraction of the full episode, `T0` is the original initial temperature,
`Ttarget` is the physical target minus `target_temperature_offset_K`, and `p`
is `intermediate_target_power`, the curve is

`Tcurve = T0 + (1 - (1 - f)^p) * (Tadjusted - T0)`,
where `Tadjusted = Ttarget - target_temperature_offset_K`.

The intermediate threshold is `max(Tadjusted, Tcurve)`. Larger exponents bring
the milestone closer to the adjusted target earlier in the episode. At the
episode deadline, the physical target is used, with zero target tolerance. The model
only enforces this milestone at interval-boundary states; it does not ensure
the physical FMU reaches the target. If an intermediate milestone is already
at or above the observed initial temperature for a solve, current model
configuration validation can reject the solve. This edge case is not silently
converted into a successful plan.

## Results and diagnostics

On normal episode completion, the environment writes result files under the
configured results directory:

- `<run_name>_trajectory.csv`: one row per environment step, including the
  initial state. Each later row describes the resulting state after the
  preceding action and includes `env_step`, `solve_id`, `mpc_interval`,
  solution quality, measured temperatures, action, power, realized price and
  cost. `predicted_temperature_at_mpc_interval_end_K` refers to the next MPC
  boundary; `predicted_temperature_next_K` remains as a compatibility alias.
- `<run_name>_solves.csv`: one row per solve, including solve ID, trigger,
  timestamp, SCIP status, acceptance, solution quality, gap, objective/bound,
  first-stage and horizon lengths, and retry step.
- `<run_name>_mpc_plan.csv`: one row per scenario and predicted MPC interval
  for accepted solves, including timestamps, prices, actions, and predicted
  temperatures. Rejected solves have no plan rows.

Solve IDs start at 1 per episode; MPC interval indices start at 0 per solve.
The solve and plan files are written when at least one solve was recorded.
These CSVs are written on normal episode completion, not retroactively for
an interrupted episode.

Set `solver.save_diagnostics` to `true` to save a unique per-solve temporary
directory. It contains input metadata, scenario prices, any generated warm
start, feasible incumbent trajectories when available, and `scip.log` with
presolve, search, termination and warm-start feasibility details. The
`solve.json` records actual `relative_gap` separately from the configured
`solver_relative_gap`. SCIP diagnostics persist until the temporary directory
is cleaned up and do not change the acceptance policy.

## Related documentation and tests

- [Stochastic MILP formulation](./STOCHASTIC_COOLING_MILP.md)
- [Price forecasting and synthetic scenario generation](./PRICE_FORECASTING.md)
- [Controller implementation](../experiments/MILP_MPC/controller/StocMILP_based_controller_GT.py)
- [Controller configuration](../experiments/MILP_MPC/config/stochastic_milp_mpc.json)

Run the focused controller tests from the repository root:

```bash
PYTHONPATH=experiments/MILP_MPC:experiments/MILP_MPC/tests \
  uv run python -m unittest -v test_stochastic_reoptimization
```
