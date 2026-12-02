# Implemented stochastic cooling MILP

This document describes the stochastic formulation implemented in
[`stochastic_cooling_milp.py`](../experiments/MILP_MPC/cooling_model/stochastic_cooling_milp.py)
and the native SCIP implementation in
[`stochastic_cooling_scip.py`](../experiments/MILP_MPC/cooling_model/stochastic_cooling_scip.py).
It is a standalone prediction and optimization model: it does not call the FMU,
generate forecasts, calculate milestones, or implement an MPC controller.

## Indices and inputs

Let $s=0,\ldots,S-1$ index price scenarios, $t=0,\ldots,N-1$ index
intervals, and $t=0,\ldots,N$ index temperature states. The inputs are:

| Input | Meaning |
|---|---|
| `physical` | A `CoolingConfig` with the run's initial and target temperatures and target tolerance, breakpoints, tank properties, EER, durations, ambient inputs, solver and piecewise representation. |
| `prices_EUR_per_kWh` | One length-$N$ price trajectory per scenario, in EUR/kWh. |
| `probabilities` | One nonnegative probability per scenario, summing to one. |
| `first_stage_intervals` | Number $K$ of intervals with shared cooling actions, from 0 to $N$. |
| `deadline_state` | Optional state index $D$ from 1 to $N$; if present, completion is required by that state. |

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

The stochastic configuration also checks that price trajectories have length
$N$ and finite entries, probabilities are finite and nonnegative and sum to
one within an absolute tolerance of $10^{-9}$, and the stage boundary is an
integer interval count. If a deadline is supplied, it must be a state index
between 1 and $N$, and the target plus tolerance must be finite.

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

For each scenario $s$ and state $t=0,\ldots,N$, the temperature and completion
variables satisfy

$$
L\leq T_{s,t}\leq H\quad[\mathrm K],
\qquad z_{s,t}\in\{0,1\}.
$$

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

For each scenario and interval, both implementations evaluate the piecewise
linear interpolation at the interval-start temperature $T_{s,t}$. Pyomo uses
`Piecewise`; native SCIP uses interpolation weights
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

### On/off cooling and completion constraints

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
interpolated capacity ($u_{s,t}=1$, $v_{s,t}=q_{s,t}$). Cooling is disabled
after completion, and completion is monotonic:

$$
u_{s,t}\leq1-z_{s,t},\qquad
z_{s,t+1}\geq z_{s,t}.
$$

The initial temperature is common to all scenarios:

$$
T_{s,0}=T_{\mathrm{initial}}.
$$

In an intermediate run, $z_{s,t}=0$ at every state. For a deadline run, let
$A=\texttt{physical.target\_temperature\_K}$ and
$B=A+\texttt{physical.target\_temperature\_tolerance\_K}$. The completion
flag and temperature are linked at every state:

$$
\begin{aligned}
T_{s,t}&\leq H+(B-H)z_{s,t},\\
T_{s,t}&\geq B-(B-A)z_{s,t}.
\end{aligned}
$$

Together with the breakpoint bounds, $z_{s,t}=1$ requires
$A\leq T_{s,t}\leq B$, while $z_{s,t}=0$ requires $B\leq T_{s,t}\leq H$.
At exactly $B$, either flag is feasible: completion can be delayed at that
boundary. If the initial temperature is inside the band, completion may occur
at state 0; strictly below $B$ it is required.

## Two stages and objective

For $K=$ `first_stage_intervals`, the model imposes

$$
u_{s,t}=u_{0,t},\qquad s>0,\quad t=0,\ldots,K-1.
$$

Actions from interval $K$ onward may differ by scenario. Thus $K=0$ shares no
actions, while $K=N$ shares all of them. Temperatures, capacities, and powers
remain scenario-specific. Later prices can influence the shared decisions
through the objective, which minimizes expected electricity cost:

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

## Temperature dynamics and completion

While a scenario is incomplete, forward-Euler dynamics apply:

$$
T_{s,t+1}=T_{s,t}+\frac{\Delta t_t}{V\rho c_p}
\left[UA(T_{\mathrm{amb},t}-T_{s,t})-1000v_{s,t}\right].
$$

The $1000$ converts applied power from kW to W. Once $z_{s,t}=1$, cooling is
forced off, the thermal dynamics are relaxed, and remaining temperature states
are frozen. These frozen values are placeholders after the modeled scenario
ends, not predictions of ambient heat exchange. Intermediate runs never set
the completion flag, so the dynamics apply throughout the horizon.

### Big-M thermal relaxation and frozen states

For each interval, define

$$
\Delta T_{s,t}=T_{s,t+1}-T_{s,t},
\qquad
r_{s,t}=\Delta T_{s,t}
-\frac{\Delta t_t}{M}
\left[UA(T_{\mathrm{amb},t}-T_{s,t})-1000v_{s,t}\right].
$$

The balance residual is constrained by

$$
\begin{aligned}
r_{s,t}&\leq B_tz_{s,t},\\
r_{s,t}&\geq-B_tz_{s,t},
\end{aligned}
\quad
B_t=H-L+\frac{\Delta t_t}{M}
\left[
UA\max\bigl(|T_{\mathrm{amb},t}-L|,|T_{\mathrm{amb},t}-H|\bigr)
+1000q_{\max}
\right].
$$

When incomplete, these inequalities enforce the forward-Euler balance
$r_{s,t}=0$. When complete, the model instead freezes the remaining trajectory:

$$
\begin{aligned}
\Delta T_{s,t}&\leq(H-L)(1-z_{s,t}),\\
\Delta T_{s,t}&\geq-(H-L)(1-z_{s,t}).
\end{aligned}
$$

Consequently, a completed state has no further cooling or ambient-temperature
evolution; its later temperatures are placeholders. If ambient temperatures
are omitted when $UA=0$, SCIP substitutes zero, which does not affect the
heat-transfer term.

## Hard terminal requirements

For every scenario, the selected terminal condition is

$$
\begin{cases}
T_{s,N}\leq A,
&\text{if }\texttt{deadline\_state}=\texttt{None},\\
z_{s,D}=1,\quad D=\texttt{deadline\_state},
&\text{otherwise}.
\end{cases}
$$

- **Intermediate horizon** (`deadline_state=None`): every scenario must satisfy
  $T_{s,N}\leq A$. The configured target is the intermediate milestone; its
  tolerance is not applied. The model does not calculate the milestone.
- **Deadline within the horizon** (`deadline_state=D`): every scenario must
  satisfy $z_{s,D}=1$, requiring $A\leq T_{s,D}\leq B$. Completion may occur
  earlier and freezes the remaining states.

The deadline band is inclusive: MILP constraints do not express strict
inequalities. The upper bound permits temperatures above the exact target, so
the caller must ensure the tolerance is acceptable for the physical process.
The model does not check a separate FMU target or apply the deterministic
controller's target offset.

**Discrete intervals can skip the band.** A full cooling interval can take
the modeled temperature from above $B$ to below $A$ without an interval-boundary
state in the band. The model cannot mark completion during an interval, so a
deadline run may be infeasible even when the real process passes through the
band between boundaries. Shorter intervals can help, but feasibility is not
guaranteed.

## Building and solving the Pyomo model

Construct a `StochasticCoolingConfig`, then call
`StochasticCoolingOptimizer(config, time_limit_s=...).build()` and
`optimizer.solve(model)`. The optimizer inherits the shared
`BaseCoolingOptimizer` interface and delegates solving to the deterministic
`solve_model` function.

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
solves its own native SCIP model. Its temperature dynamics, non-anticipativity,
terminal requirements, objective, and after-completion placeholders are the
same as described above. Both `SOS2` and a binary convex-combination (`CC`)
piecewise representation are supported. The `physical.solver` field is
validated by the shared configuration but does not select the SCIP backend.

Construct the optimizer with `relative_gap=0.05` by default, optionally set
`time_limit_s`, build the model and call `solve(model)`. The returned
`SCIPCoolingResult` includes the SCIP status, whether the result was accepted,
objective, dual bound, SCIP relative gap, trajectories, and whether a warm
start was submitted. Trajectories and objective are omitted for a rejected
result. SCIP's relative gap uses
`abs(primal_bound - dual_bound) / min(abs(primal_bound), abs(dual_bound))`,
with special handling for zero or opposite-sign bounds; it may report an
infinite gap. Only an optimal solution, or an incumbent whose finite
solver-reported gap and finite bound meet the configured threshold, is
accepted. A time limit does not by itself make an incumbent acceptable.

By default a greedy trajectory is constructed independently for each scenario.
At each interval it interpolates capacity at the current temperature, computes
the no-cooling and full-cooling next temperatures, and turns cooling on only
when the scenario is incomplete and full cooling keeps the next temperature
at or above the physical lower bound for intermediate runs, or the target for
deadline runs. In a deadline run it marks completion when the initial or next
temperature is at or below the upper edge of the target band; subsequent states
are held constant. Intermediate candidates remain incomplete. The candidate
includes interpolation variables, and SCIP checks all
model constraints before submission. An infeasible or unretained candidate is
not used. This price-independent heuristic is not a guarantee of feasibility
or improved runtime. Disable it with `use_heuristic_start=False`.

The default relative-gap limit is 0.05. An optional positive finite
`time_limit_s` sets SCIP's time limit. A result is accepted if SCIP reports
`optimal`, or if it reports an incumbent with one of `gaplimit`, `timelimit`,
`nodelimit`, `stallnodelimit`, or `totalnodelimit` and both its dual bound and
relative gap are finite and its gap is no greater than the configured limit.
A time limit alone does not make an incumbent acceptable. Rejected results
contain no objective or trajectories.

The existing native SCIP tests compare the objective with the Pyomo model and
cover both interpolation representations, recourse, duration-dependent dynamics,
hard requirements, infeasibility, validated starts, and gap acceptance. They
also need updating for the current target configuration:

```bash
uv run python -m unittest discover -s experiments/MILP_MPC/tests -p test_stochastic_cooling_scip.py -v
```

## Not yet implemented

The stochastic MPC controller, milestone calculation and FMU integration
runner remain future work. Standalone price-forecasting components exist but
are not integrated with this cooling model.