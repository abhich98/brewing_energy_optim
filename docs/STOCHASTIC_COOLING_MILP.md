# Native SCIP stochastic cooling MILP

This document describes the native SCIP formulation in
[`stochastic_cooling_scip.py`](../experiments/MILP_MPC/cooling_model/stochastic_cooling_scip.py).
The separate Pyomo implementation in
[`stochastic_cooling_milp.py`](../experiments/MILP_MPC/cooling_model/stochastic_cooling_milp.py)
still uses its earlier terminal and frozen-completion formulation and accepts
negative prices. The native SCIP model is a standalone prediction and optimization model: it does not call the FMU,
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
| `deadline_state` | Optional state index $D$ from 1 to $N$; if present, a state must enter the target band by $D$. |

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

The shared stochastic configuration checks that prices are finite and each
trajectory has length $N$. The native SCIP optimizer additionally rejects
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
at forecast time, whether scenario entries are aligned to actual clock times,
or whether published prices are identical across scenarios. Those checks are
the caller's responsibility. The interval count makes the stage boundary an
interval boundary; the model does not split intervals.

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

The Pyomo model also exposes `power_W = 1000 * power_kW`.

The breakpoint capacity values use the same empirical correlation as the
deterministic model:

$$
q(T_{\mathrm K}) =
\frac{16450(T_{\mathrm K}-273.15)^{1.33}-4603}{1000}
\quad[\mathrm{kW}].
$$

For each scenario and interval, the piecewise linear interpolation is evaluated
at the interval-start temperature $T_{s,t}$. Pyomo can use `Piecewise`; native
SCIP uses interpolation weights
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

For $K=$ `first_stage_intervals`, the model imposes

$$
u_{s,t}=u_{0,t},\qquad s>0,\quad t=0,\ldots,K-1.
$$

Actions from interval $K$ onward may differ by scenario. Thus $K=0$ shares no
actions, while $K=N$ shares all of them. Although temperatures, capacities,
and powers are scenario-indexed, the common initial temperature, physics,
ambient inputs, and shared actions make temperatures identical through state
$K$ and capacities and powers identical during intervals $t<K$ (up to solver
tolerances). If $K<N$, capacities at interval $K$ are still identical, but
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
For comparison with historical FMU reporting, the caller must prepare interval
prices consistently with the interval-end price convention described in
[`README.md`](../README.md); the stochastic model does not perform that
aggregation.

## Temperature dynamics

For every scenario and interval, including after any target-band entry,
forward-Euler dynamics apply:

$$
T_{s,t+1}=T_{s,t}+\frac{\Delta t_t}{V\rho c_p}
\left[UA(T_{\mathrm{amb},t}-T_{s,t})-1000v_{s,t}\right].
$$

The $1000$ converts applied power from kW to W. Temperature is never frozen,
and there is no big-M relaxation of the heat balance. If ambient temperatures
are omitted when $UA=0$, a zero placeholder has no effect on the heat-transfer
term.

## Intermediate target and deadline band entry

Let $A=\texttt{physical.target\_temperature\_K}$ and
$B=A+\texttt{physical.target\_temperature\_tolerance\_K}$.

For every scenario, the applicable horizon requirement is

$$
\begin{cases}
T_{s,t}\leq A\text{ for some }t\in\{0,\ldots,N\},
&\text{if }\texttt{deadline\_state}=\texttt{None},\\
A\leq T_{s,t}\leq B\text{ for some }t\in\{0,\ldots,D\},
&\text{otherwise}.
\end{cases}
$$

- **Intermediate horizon** (`deadline_state=None`): every scenario must satisfy
  $T_{s,t}\leq A$ at some state $t\in\{0,\ldots,N\}$. The configured target
  is the intermediate milestone; its tolerance is not applied. The model does
  not calculate the milestone and does not require the final state to stay
  below it.
- **Deadline within the horizon** (`deadline_state=D`): every scenario must
  enter the band at an interval-boundary state no later than $D$. Entry at
  state 0 counts. It need not remain in the band at $D$ or at the final state.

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

For a deadline run, the selected state must be in the band:

$$
\begin{aligned}
T_{s,t}&\geq A-(A-L)(1-b_{s,t}),\\
T_{s,t}&\leq B+\max(0,H-B)(1-b_{s,t}).
\end{aligned}
$$

When $b_{s,t}=1$, the corresponding condition applies. When it is zero, the
inequalities impose no restrictions beyond $L\leq T_{s,t}\leq H$.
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

Removing the frozen-state constraints may improve solve times, but the witness
binaries still introduce combinatorial choices. Any performance improvement
must be measured on representative instances rather than assumed.

The deadline band is inclusive: MILP constraints do not express strict
inequalities. The upper bound permits temperatures above the exact target, so
the caller must ensure the tolerance is acceptable for the physical process.
The model does not check a separate FMU target or apply the deterministic
controller's target offset.

**Discrete intervals can skip the band.** A full cooling interval can take
the modeled temperature from above $B$ to below $A$ without an interval-boundary
state in the band. The model cannot witness band entry during an interval, so a
deadline run may be infeasible even when the real process passes through the
band between boundaries. Shorter intervals can help, but feasibility is not
guaranteed.

## Pyomo implementation

Construct a `StochasticCoolingConfig`, then call
`StochasticCoolingOptimizer(config, time_limit_s=...).build()` and
`optimizer.solve(model)`. The optimizer inherits the shared
`BaseCoolingOptimizer` interface and delegates solving to the deterministic
`solve_model` function. These calls build the earlier Pyomo formulation, not
the native SCIP witness formulation described above: the Pyomo model freezes
after completion, requires the intermediate target at the final state, and
does not reject negative prices.

The solver must be available through Pyomo. An infeasible result is returned
without loading a solution. Only a result reported as optimal with solver
status `ok` is loaded into the model; an unproven feasible incumbent, such as
one returned at a time limit, is not accepted and raises an error. Read the
solver result before using model variables.

The existing Pyomo-focused tests in
[`test_stochastic_cooling_milp.py`](../experiments/MILP_MPC/tests/test_stochastic_cooling_milp.py)
were written against the former `model` package name and the previous target
configuration; they need updating for the current interface.

## Native PySCIPOpt implementation

`SCIPStochasticCoolingOptimizer` uses the same validated
`StochasticCoolingConfig` and capacity function as the Pyomo model. It is
therefore not yet independent of the Pyomo package, although it builds and
solves its own native SCIP model. Both
`SOS2` and a binary convex-combination (`CC`) piecewise representation are
supported. The `physical.solver` field is validated by the shared configuration
but does not select the SCIP backend.

Construct the optimizer with `relative_gap=0.05` by default, optionally set
`time_limit_s`, build the model and call `solve(model)`. The returned
`SCIPCoolingResult` includes the SCIP status, whether the result was accepted,
objective, dual bound, SCIP relative gap, trajectories, the selected
`witness_state` for each scenario, and whether a warm
start was submitted. Trajectories and objective are omitted for a rejected
result. SCIP's relative gap uses
`abs(primal_bound - dual_bound) / min(abs(primal_bound), abs(dual_bound))`,
with special handling for zero or opposite-sign bounds; it may report an
infinite gap. Only an optimal solution, or an incumbent whose finite
solver-reported gap and finite bound meet the configured threshold, is
accepted. A time limit does not by itself make an incumbent acceptable.
The open-loop runner writes this solver-reported ratio as
`relative_gap_ratio` in `summary.json`; it is not a percentage. The configured
`solver.relative_gap` remains the stopping/acceptance threshold.

By default a greedy trajectory is constructed independently for each scenario.
It cools toward the applicable target while avoiding a step below the
breakpoint minimum, or below the target before a deadline-band witness. After
finding a witness it stays off unless cooling is needed to prevent exceeding
the upper breakpoint. It applies the normal dynamics for the full horizon and
selects the first qualifying state. SCIP checks the complete candidate before
submission. An infeasible or unretained candidate is not used. This
price-independent heuristic is not a guarantee of feasibility or improved
runtime. Disable it with `use_heuristic_start=False`.

The former `completed` fields have been replaced by model `witness` variables
and result `witness_state` indices; a witness is not a monotonic completion
flag.

The default relative-gap limit is 0.05. An optional positive finite
`time_limit_s` sets SCIP's time limit. A result is accepted if SCIP reports
`optimal`, or if it reports an incumbent with one of `gaplimit`, `timelimit`,
`nodelimit`, `stallnodelimit`, or `totalnodelimit` and both its dual bound and
relative gap are finite and its gap is no greater than the configured limit.
A time limit alone does not make an incumbent acceptable. Rejected results
contain no objective or trajectories.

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
It selects the 2025-11-08 13:00 Europe/Berlin forecast origin, all ten scenario
columns and their recorded probabilities, a 72-hour horizon and deadline, and
a 287.65 K to 275.15 K cooling run with a 0.05 K deadline tolerance. Its
physical inputs match the existing open-loop tank properties, use no ambient
heat transfer, and use the CC representation. The first-stage length is derived
from the selected origin's contiguous `is_known` prefix, not assumed to be
24 hours; for this origin it is 35 hours. Known-stage prices for all scenarios
are replaced with `scenario_000` values, and any replacements are counted.
Forecast timestamps are UTC interval starts.

**Price assumption:** at the user's request, the runner treats the supplied
CSV values as *net* EUR/kWh, adds 0.033 EUR/kWh, and applies 19% VAT when the
subtotal is positive. However, the forecasting provider documents this same
CSV as already **gross**, and its saved configuration already contains those
charges. The selected treatment can therefore apply them twice; the runner
logs a warning and records the assumption. Confirm the input's provenance
before interpreting the costs as an industrial tariff. Set `input_price_basis`
to `gross` to use already-gross values without adding the charges again. The configured
`floor_zero` policy then replaces any negative converted gross prices with
zero and reports their count; this deliberately changes the price scenarios.
Set the policy to `reject` to fail instead. Zero prices remain valid.

Paths in the JSON are relative to `experiments/MILP_MPC`. Use `--config` to
choose another configuration and `--output-dir` to specify a new, non-existing
output directory. Otherwise, each run creates a uniquely named directory
under `results/stochastic_cooling_scip`. Its `summary.json` records the input
configuration, transformation counts, probabilities, solver status, gap and
witness states. For an accepted solution, `schedule.csv` contains one row per
scenario and interval with prices, temperatures, cooling power, energy and
cost. A rejected solution writes only the summary and exits with an error.
The runner does not execute or compare an FMU trajectory.

## Not yet implemented

The stochastic MPC controller, milestone calculation and FMU integration
runner remain future work. Standalone price-forecasting components exist but
are not integrated with this cooling model.