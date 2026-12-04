# Native SCIP stochastic cooling MILP

This document describes the native SCIP formulation in
[`stochastic_cooling_scip.py`](../experiments/MILP_MPC/cooling_model/stochastic_cooling_scip.py).
The native SCIP model is a standalone prediction and optimization model: it does not call the FMU,
generate forecasts, calculate milestones, or implement an MPC controller.

## Indices and inputs

Let $s=0,\ldots,S-1$ index price scenarios, $t=0,\ldots,N-1$ index
intervals, and $t=0,\ldots,N$ index temperature states. The inputs are:

| Input | Meaning |
|---|---|
| `physical` | A `CoolingConfig` with the run's initial and target temperatures and target tolerance, breakpoints, tank properties, EER, durations, ambient inputs, solver and piecewise representation. |
| `prices_EUR_per_kWh` | One length-$N$ nonnegative price trajectory per scenario, in EUR/kWh. |
| `probabilities` | One nonnegative probability per scenario, summing to one. |
| `first_stage_intervals` | Number $K$ of intervals with shared cooling actions, from 0 to $N$. |
| `deadline_state` | Optional state index $D$ from 1 to $N$; if present, a state must be at or below target plus tolerance by $D$. |

The horizon length $N$ comes from `physical.prices_EUR_per_kWh`. Those
deterministic price values are validated but **are not used in the stochastic
objective**; the scenario trajectories supply its prices. Durations must be
explicitly supplied in `physical.interval_durations_s`. The same durations,
initial temperature, physical parameters and ambient trajectory apply to all
scenarios; only prices vary by scenario.

The caller supplies each run's initial temperature and its intermediate
milestone or final target in `physical.initial_temperature_K` and
`physical.target_temperature_K`. It also supplies fixed breakpoints covering
the desired process-wide temperature range, with any additional headroom
needed for ambient heating or measured temperatures. The stochastic model
does not read process-wide initial and target values from a separate config file
or generate breakpoints; it cannot verify that they cover the entire process.

`CoolingConfig` validates finite physical inputs, positive tank properties and
EER, positive aligned durations, nonnegative heat-transfer coefficient,
breakpoint ordering and bounds, and the solver and piecewise representation.
An ambient value is required for every interval when $UA>0$; when $UA=0$,
ambient inputs may be omitted. Breakpoints can extend below 275.15 K, where
the empirical capacity correlation is extrapolated, provided the first
breakpoint is at least 273.15 K and has nonnegative capacity.

The shared stochastic configuration checks that prices are finite, each
trajectory has length $N$, and prices match exactly across scenarios for
every interval before $K$. The native SCIP optimizer additionally rejects
negative scenario prices.
Zero prices are allowed. The unused deterministic prices in `physical` are
not part of this nonnegative-price check. Probabilities must be finite and
nonnegative and sum to one within an absolute tolerance of $10^{-9}$, and
the stage boundary must be an integer interval count. If a deadline is supplied,
it must be a state index between 1 and $N$, and the target plus tolerance must
be finite. Negative electricity prices can occur in practice; this
restriction means such scenarios cannot be represented without changing the
input policy.

The model has no timestamps and cannot check whether prices were published
at forecast time or whether scenario entries are aligned to actual clock
times. Those checks are the caller's responsibility. The interval count makes
the stage boundary an interval boundary; the model does not split intervals.

## Variables and cooling capacity

Let $\theta_0<\cdots<\theta_{J-1}$ be the configured temperature breakpoints,
with $L=\theta_0$, $H=\theta_{J-1}$, and
$q_j=\texttt{cooling\_capacity\_W}(\theta_j)/1000$ in kW. Define
$q_{\min}=q_0$, $q_{\max}=q_{J-1}$, and thermal mass
$M=V\rho c_p$ in J/K.

For each scenario $s$ and state $t=0,\ldots,N$, temperature satisfies

$$
L\leq T_{s,t}\leq H\quad[\mathrm K].
$$

Binary indicator $b_{s,t}$ selects a state that witnesses the applicable
intermediate or deadline requirement. It is not a
completion flag and does not freeze temperature or disable cooling.

For each scenario $s$ and interval $t=0,\ldots,N-1$, the cooling action,
available capacity, and applied power satisfy

$$
u_{s,t}\in\{0,1\},\qquad
q_{\min}\leq q_{s,t}\leq q_{\max},\qquad
0\leq v_{s,t}\leq q_{\max}\quad[\mathrm{kW}].
$$

The breakpoint capacity values use the same empirical correlation as the
deterministic model:

$$
q(T_{\mathrm K}) =
\frac{16450(T_{\mathrm K}-273.15)^{1.33}-4603}{1000}
\quad[\mathrm{kW}].
$$

For each scenario and interval, the piecewise linear interpolation is evaluated
at the interval-start temperature $T_{s,t}$. SCIP uses interpolation weights
$\lambda_{s,t,j}\in[0,1]$:

$$
\sum_{j=0}^{J-1}\lambda_{s,t,j}=1,\qquad
T_{s,t}=\sum_{j=0}^{J-1}\theta_j\lambda_{s,t,j},\qquad
q_{s,t}=\sum_{j=0}^{J-1}q_j\lambda_{s,t,j}.
$$

The weights must lie on one breakpoint or between two adjacent breakpoints:

- **SOS2:** SCIP declares $\lambda_{s,t,0},\ldots,\lambda_{s,t,J-1}$ an SOS2
  set ordered by $\theta_j$.
- **CC (convex combination):** introduce a binary $y_{s,t,j}$ for each
  segment $j=0,\ldots,J-2$ and impose

  $$
  \sum_{j=0}^{J-2}y_{s,t,j}=1,\qquad y_{s,t,j}\in\{0,1\},
  $$

  $$
  \lambda_{s,t,j}\leq
  \begin{cases}
  y_{s,t,0},&j=0,\\
  y_{s,t,j-1}+y_{s,t,j},&0<j<J-1,\\
  y_{s,t,J-2},&j=J-1.
  \end{cases}
  $$

Thus only the selected segment's two endpoint weights can be nonzero. The
capacity curve is defined for interval-start states, not the terminal state.

### On/off cooling constraints

The four linear inequalities below encode $v_{s,t}=u_{s,t}q_{s,t}$:

$$
\begin{aligned}
v_{s,t} &\leq q_{\max}u_{s,t},\\
v_{s,t} &\geq q_{\min}u_{s,t},\\
v_{s,t} &\leq q_{s,t}-q_{\min}(1-u_{s,t}),\\
v_{s,t} &\geq q_{s,t}-q_{\max}(1-u_{s,t}).
\end{aligned}
$$

Therefore cooling is either off ($u_{s,t}=0$, $v_{s,t}=0$) or operates at the
interpolated capacity ($u_{s,t}=1$, $v_{s,t}=q_{s,t}$).

The initial temperature is common to all scenarios:

$$
T_{s,0}=T_{\mathrm{initial}}.
$$

## Two stages and objective

For $K=$ `first_stage_intervals`, the model uses common physical variables
throughout the first stage:

$$
T_{s,t}=T_t,\quad b_{s,t}=b_t\quad(t\leq K),\qquad
(u,q,v,\lambda,y)_{s,t}=(u,q,v,\lambda,y)_t\quad(t<K).
$$

These are shared SCIP variables, not duplicated variables tied by equality
constraints. Witness variables exist only through state $W$; $y$ exists only
with the CC representation. Actions from interval $K$ onward may differ by
scenario. Thus $K=0$ shares no actions, while $K=N$ shares all of them.
If $K<N$, capacities at interval $K$ are still identical, but
actions and powers may differ; subsequent temperatures may diverge.
Later prices can influence the shared decisions through the objective, which
minimizes expected electricity cost:

$$
\min\sum_{s=0}^{S-1}\pi_s\sum_{t=0}^{N-1}
p_{s,t}\frac{v_{s,t}\Delta t_t}{3600\,\mathrm{EER}}.
$$

Here $p_{s,t}$ is in EUR/kWh, $v_{s,t}$ in kW and $\Delta t_t$ in seconds.
The model uses the supplied price for each entire interval, including
variable-duration intervals. It does not derive prices from timestamps.
The caller supplies the interval prices; the stochastic model does not
perform price resampling or endpoint aggregation.

## Temperature dynamics

For every scenario and interval, including after any target witness,
forward-Euler dynamics apply:

$$
T_{s,t+1}=T_{s,t}+\frac{\Delta t_t}{V\rho c_p}
\left[UA(T_{\mathrm{amb},t}-T_{s,t})-1000v_{s,t}\right].
$$

The $1000$ converts applied power from kW to W. Temperature is never frozen,
and there is no big-M relaxation of the heat balance. If ambient temperatures
are omitted when $UA=0$, a zero placeholder has no effect on the heat-transfer
term.

## Intermediate target and deadline threshold

Let $A=\texttt{physical.target\_temperature\_K}$ and
$B=A+\texttt{physical.target\_temperature\_tolerance\_K}$.

For every scenario, the applicable horizon requirement is

$$
\begin{cases}
T_{s,t}\leq A\text{ for some }t\in\{0,\ldots,N\},
&\text{if }\texttt{deadline\_state}=\texttt{None},\\
T_{s,t}\leq B\text{ for some }t\in\{0,\ldots,D\},
&\text{otherwise}.
\end{cases}
$$

- **Intermediate horizon** (`deadline_state=None`): every scenario must satisfy
  $T_{s,t}\leq A$ at some state $t\in\{0,\ldots,N\}$. The configured target
  is the intermediate milestone; its tolerance is not applied. The model does
  not calculate the milestone and does not require the final state to stay
  below it.
- **Deadline within the horizon** (`deadline_state=D`): every scenario must
  reach at or below $B$ at an interval-boundary state no later than $D$.
  State 0 counts. The temperature may be below $A$ and need not remain
  below $B$ at $D$ or at the final state.

The SCIP formulation introduces a binary witness $b_{s,t}$ for each scenario
and $t=0,\ldots,W$, where $W=N$ for intermediate runs and $W=D$ for deadline
runs:

$$
\sum_{t=0}^{W}b_{s,t}=1,\qquad b_{s,t}\in\{0,1\}.
$$

For an intermediate run, the selected state satisfies

$$
T_{s,t}\leq A+(H-A)(1-b_{s,t}).
$$

For a deadline run, the selected state must be at or below the upper threshold:

$$
T_{s,t}\leq B+(H-B)(1-b_{s,t}).
$$

When $b_{s,t}=1$, the corresponding condition applies. When it is zero, the
inequalities impose no restrictions beyond $L\leq T_{s,t}\leq H$.
If $B\geq H$, the deadline threshold is automatically satisfied by every
permitted temperature.
Exactly one state is selected as a witness, but the temperature may satisfy
the condition at other states too; the witness need not be the first.
The formulation has no completion binaries or big-M thermal relaxation,
but witness selection still uses binary variables and big-M bounds.

The objective still includes all intervals through $N$, including those after
the selected witness. Entry itself neither switches off cooling nor ends the
cost calculation. Later temperatures may rise or fall, but remain constrained
to $[L,H]$ and must follow the dynamics. In particular, ambient heat may
require subsequent cooling to stay below $H$; post-entry conditions can affect
the earlier schedule. With zero prices, zero-probability scenarios, or zero
capacity, extra cooling actions may be equally optimal even with nonnegative
prices. If the physical process ends on entry, these post-entry costs and
constraints are modeling approximations, not a faithful simulation of that
stopping rule.

The threshold is inclusive: MILP constraints do not express strict
inequalities. The upper bound permits temperatures above the exact target, so
the caller must ensure the tolerance is acceptable for the physical process.
The model does not check a separate FMU target or apply the deterministic
controller's target offset.

**Discrete intervals can skip the band.** A cooling interval can take
temperature from above $B$ to below $A$ without an interval-boundary state in
$[A,B]$. Such a state satisfies the current upper-threshold constraint, but
the model does not establish that the real process remains in the band.
Temperature is evaluated only at interval boundaries.

## Native PySCIPOpt implementation

`SCIPStochasticCoolingOptimizer` uses `StochasticCoolingConfig` and the shared
capacity function; their modules import Pyomo even though the optimizer builds
and solves a native SCIP model. Both
`SOS2` and a binary convex-combination (`CC`) piecewise representation are
supported. The `physical.solver_name` field is validated by the shared configuration
but does not select the SCIP backend.

Construct the optimizer with `relative_gap=0.05` and
`solution_acceptance_criteria="relative_gap"` by default, optionally set
`time_limit_s`, build the model and call `solve(model)`. The returned
`SCIPCoolingResult` includes the SCIP status, whether the result was accepted,
objective, dual bound, SCIP relative gap, trajectories, the selected
`witness_state` for each scenario, and whether a warm
start was submitted. Trajectories and objective are omitted for a rejected
result. SCIP's relative gap uses
`abs(primal_bound - dual_bound) / min(abs(primal_bound), abs(dual_bound))`,
with special handling for zero or opposite-sign bounds; it may report an
infinite gap.
The open-loop runner writes this solver-reported ratio as
`relative_gap_ratio` in `summary.json`; it is not a percentage. An unavailable
or infinite solver-reported gap is recorded as `null`.

By default the warm start estimates first-stage and recourse cooling counts
using a greedy simulation. Its first-stage intermediate temperature divides
the initial-to-threshold temperature difference in proportion to first-stage
duration. It chooses up to one more interval than the greedy count, ranking
first-stage intervals by probability-weighted price times duration and
recourse intervals by each scenario's price times duration. Recourse selection
ends at the deadline, if present. It simulates the resulting trajectories,
selects qualifying witnesses, and after the deadline turns cooling on only
when necessary to avoid the upper breakpoint and feasible with respect to the
lower breakpoint. SCIP checks the complete candidate and prints violations
before rejecting an infeasible start. A rejected or unretained candidate is
not used; the heuristic does not guarantee feasibility or improved runtime.
Disable it with `use_heuristic_start=False`.

`solution_acceptance_criteria` selects one of two policies:

- `"relative_gap"` accepts a feasible optimal solution, or an incumbent with
  finite bound and gap no greater than `relative_gap` after `gaplimit`,
  `timelimit`, `nodelimit`, `stallnodelimit`, or `totalnodelimit`.
- `"warm_start_retained"` accepts a proven-optimal solution, or the best
  feasible incumbent after one of those limit statuses regardless of its bound
  or gap, provided SCIP retained the warm start. An accepted incumbent after a
  limit is no worse than the warm start for the model's objective, but its
  actual optimality and physical performance are not guaranteed.

`relative_gap` controls SCIP's stopping gap in both modes and must be
finite between 0 and 1. In `"relative_gap"` mode it is also the acceptance
threshold. An optional positive finite `time_limit_s` sets SCIP's time limit. Rejected
results contain no objective or trajectories.

The native SCIP tests cover interpolation, recourse, duration-dependent
dynamics, witness requirements, infeasibility, warm starts, and gap acceptance:

```bash
uv run python -m unittest discover -s experiments/MILP_MPC/tests -p test_stochastic_cooling_scip.py -v
```

## Forecast-driven open-loop validation

From the repository root, run:

```bash
uv run python experiments/MILP_MPC/run_stochastic_cooling_scip_open_loop_validation.py
```

The default configuration is
[`stochastic_cooling_scip_open_loop_validation.json`](../experiments/MILP_MPC/config/stochastic_cooling_scip_open_loop_validation.json).
It selects the 2025-11-08 13:00 Europe/Berlin forecast origin, all scenario
columns and their recorded probabilities, a 72-hour horizon and deadline, and
a 287.65 K to 274.15 K cooling run with a 1.5 K deadline tolerance. Its
physical inputs match the existing open-loop tank properties, use no ambient
heat transfer, and use the CC representation. The first-stage length is derived
from the selected origin's contiguous `is_known` prefix, not assumed to be
24 hours; for this origin it is 35 hours. Known-stage prices for all scenarios
must match `scenario_000` exactly or the runner rejects the input.
Forecast timestamps are UTC interval starts.

**Price assumption:** the runner expects scenario prices already expressed
as gross EUR/kWh and does not apply taxes or levies. Confirm the input's
provenance before interpreting the costs. The configured `floor_zero` policy
replaces any negative gross prices with
zero and reports their count; this deliberately changes the price scenarios.
Set the policy to `reject` to fail instead. Zero prices remain valid.
Selected scenario probabilities are normalized to sum to one; each selected
scenario needs exactly one finite nonnegative probability and their total
must be positive. Additional rows for unselected scenarios are allowed.

Paths in the JSON are relative to `experiments/MILP_MPC`. Use `--config` to
choose another configuration and `--output-dir` to specify a new, non-existing
output directory. Otherwise, each run creates a uniquely named directory
under `results/stochastic_cooling_scip`. Its `summary.json` records the input
configuration, flooring count, probabilities, solver status, gap and
witness states. For an accepted solution, `schedule.csv` contains one row per
scenario and interval with prices, temperatures, cooling power, energy and
cost. A rejected solution writes only the summary and exits with an error.
The runner does not execute or compare an FMU trajectory.

## Closed-loop stochastic MPC with simulated scenarios

[`run_stochastic_milp_mpc.py`](../experiments/MILP_MPC/run_stochastic_milp_mpc.py)
runs the SCIP controller against the Gärtank FMU. Configure it in
[`stochastic_milp_mpc.json`](../experiments/MILP_MPC/config/stochastic_milp_mpc.json):

```bash
uv run python experiments/MILP_MPC/run_stochastic_milp_mpc.py
```

Set `paths.relpath_scenarios` to a directory containing the configured ambient
and price CSV files; the example currently uses an absolute local path. Set
`agent_specific.price_file` to the gross-price CSV. The controllers load and
validate prices; the environment receives the current and next-step realized
prices from the controller for trajectory and cost reporting. Episode start
and end are set by `scenario_time_begin` and `scenario_time_end`.
The episode uses naive Europe/Berlin local timestamps. Episodes crossing a
daylight-saving transition are explicitly rejected because the FMU's naive
clock cannot represent the missing or repeated local hour reliably.

The controller checks the measured target at every FMU step. It replans when
temperature deviates from the linearly interpolated prediction by more than
`temperature_deviation_threshold_K`, or when a new scenario vintage appears.
Additionally, an accepted but suboptimal solve or a solve with no accepted
solution is retried after `reoptimization_after` completed clock-hour MPC
intervals. A proven-optimal solve is not retried on that timer. Only an
accepted SCIP result with status `optimal` is classified as proven optimal;
accepted results with statuses such as `gaplimit` or `timelimit` are
suboptimal. A solve may begin inside a clock hour; the partial first interval
counts as one completed interval. For example, from 23:15, a retry after two
intervals occurs at 01:00. `reoptimization_after` must be a positive integer,
and `interval_duration_s` must be 3600.

The first stage comprises all intervals whose start is before the cached
vintage's exclusive publication boundary, up to the end of the optimization
horizon. Its length is recalculated at each solve; it is not a fixed controller
setting. Only these shared actions are retained for execution, never
scenario-specific recourse actions. Unexpected exhaustion of an accepted
shared plan raises an error instead of executing a recourse action. At every
solve, ambient temperature is held
at the latest measurement throughout the prediction horizon, and the same
estimate is used for every price scenario. Actual ambient temperature varies
in the FMU, so this simplification can cause temperature prediction error.
Reoptimization refreshes the estimate; it is not an ambient forecast.

Solver options are grouped under `agent_specific.solver`, using the optimizer's
parameter names. Its controller defaults are `time_limit_s: 60`,
`relative_gap: 0.05`, `solution_acceptance_criteria: "relative_gap"`,
`save_diagnostics: false`, and `use_heuristic_start: true`. This dictionary
is separate from `cooling_milp.solver_name`, which is a shared physical-model field.
Use `solver_name` instead of the former `solver` name in `cooling_milp`;
previous flat solver options must be moved into the dictionary.

The example controller config uses `"solution_acceptance_criteria":
"warm_start_retained"` and `"relative_gap": 0.05`: SCIP can stop early at a 5% gap, but an
otherwise eligible incumbent is also accepted at the time limit with a larger
or unavailable gap. Use `"relative_gap"` to require a proven bound.

Planning uses the cached price for each interval's starting clock hour,
including partial-hour intervals. Actual FMU cost reporting instead uses the
realized price at the end of each simulation step, so predicted and reported
costs may differ at hourly boundaries.

For an intermediate horizon, the witness threshold is
`max(target, curve)`, where the curve is the fourth-power milestone evaluated
at the horizon endpoint's fraction of the episode. For a horizon reaching
the deadline, the threshold is the physical target; the controller sets the
model's target tolerance to zero. If the intermediate milestone is already
at or above the observed temperature, the current `CoolingConfig` validation
rejects the solve even though the initial state would satisfy the milestone.
The controller stops cooling once the measured temperature reaches the
physical target, and the environment can end early with `stop_at_target`.
The deadline threshold does **not** guarantee the FMU actually reaches the
physical target, due to model mismatch. When SCIP has no accepted solution,
the controller logs a warning and keeps cooling until a scheduled retry or a
new vintage; missing solver dependencies and invalid inputs raise errors.

On episode completion, results are written alongside one another:

- `<run_name>_trajectory.csv` has one row per environment step (`env_step`),
  including the initial state, and a `deadline` or `target_reached` completion
  reason. A subsequent row identifies the `solve_id` and `mpc_interval` used
  for the action preceding that row's state.
- `<run_name>_solves.csv` has one row per solve, including its trigger,
  solver status, `solution_quality`, acceptance, gap, bounds and retry step.
- `<run_name>_mpc_plan.csv` has one row per scenario and predicted MPC interval
  for accepted solves, including timestamps, prices, actions and temperatures.
  Rejected solves have no plan rows. The solve and plan files are written when
  at least one solve was recorded.

Solve IDs start at 1 for each episode, and MPC interval indices start at 0 for
each solve. `predicted_temperature_at_mpc_interval_end_K` refers to the next
MPC boundary, not the next FMU step; `predicted_temperature_next_K` remains as
a compatibility alias. Files are saved on normal episode completion, not for
an interrupted episode.

Set `agent_specific.solver.save_diagnostics` to `true` to save each solve's
inputs and scenario prices, plus the generated warm-start candidate, in a
new temporary directory. The log gives the directory path. CSV files contain
prices, decisions, temperatures and interpolation values; the warm-start plot
labels whether SCIP found the candidate feasible and retained it. When SCIP
has a feasible incumbent, its trajectory and plot are saved as
`unaccepted_incumbent`, whether or not the solve is accepted; the plot states
its acceptance status. Their CSV interval column is
`mpc_interval`. `solve.json` records the actual gap as `relative_gap` and the
configured SCIP stopping gap as `solver_relative_gap`, along with the status
and acceptance criteria. `scip.log` contains SCIP's presolve, search and
termination output, including any warm-start constraint violations. The files
persist until the temporary directory is cleaned up. Diagnostics are disabled
by default and do not change the
controller's solution-acceptance policy.

### Synthetic price scenarios

[`simulator.py`](../experiments/MILP_MPC/forecasting/simulator.py) deliberately
uses **future realized prices** as the baseline for unknown hours. This is an
oracle-backed controlled experiment, not a deployable forecast: future-price
information leaks into every simulated scenario. The controller creates a
scenario vintage at each daily 13:00 Europe/Berlin issue for D+2 and D+3, then
reuses that vintage across optimizations until the next issue. It uses the
latest applicable 13:00 vintage when an episode starts between issue times.
The controller loads the hourly CSV once and passes it to the simulator,
which returns the complete vintage from D 13:00 through the end of D+3,
including the common published-price prefix. The CSV must cover that complete
window even if the episode ends earlier; missing hours cause an error.
The controller selects the needed cached hourly prices for each optimization.
Before 13:00 local time on day D, each optimization horizon ends at the end
of D+2; from 13:00 onward it ends at the end of D+3. If the episode deadline
is earlier, the horizon ends at that deadline instead. Horizon length is
derived from the active vintage and is not a fixed controller setting.

`price_scenario_simulator` configures the number of equally weighted scenarios,
random seed, `mae_EUR_per_kWh`, `jump_probability`, `jump_size_EUR_per_kWh`
and `negative_price_policy`. Independent zero-mean Gaussian errors use
standard deviation `mae_EUR_per_kWh * sqrt(pi/2)`. The configured MAE is the
theoretical expected absolute Gaussian error **before** jumps and flooring,
not a guarantee for a finite sample. Each unknown hour independently receives
a jump with the configured probability and fixed magnitude, equally likely to
be positive or negative. A deterministic seed is derived from the configured
seed and issue date, so paths stay fixed within a vintage and change at the
next daily issue.

SCIP requires nonnegative prices. `floor_zero` logs and floors negative
simulated gross prices, including negative published prices, whereas `reject`
raises an error. Flooring changes the input and the actual realized FMU cost
still uses the original historical price. The simulator accepts hourly net
EUR/MWh or gross EUR/kWh reference data, and returns the forecasting
provider's UTC-indexed `scenario_NNN` price table and `scenario`/`probability`
table. Its provider-like positional inputs and output shapes ease a future
switch, but it is not a drop-in provider replacement: the simulator needs
realized prices and additional settings, while the forecaster needs its model
and predictors and currently operates at 13:00. An adapter and corresponding
controller input changes are required.