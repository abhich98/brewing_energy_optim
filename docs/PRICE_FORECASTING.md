### **1. What the thesis actually does**

In the thesis's Section 2.3.1.3 and 8.1.1.2 (printed page 173), von Hayn describes the gross price as the **ENTSO-E Day-Ahead net price plus taxes and levies**. The dissertation does not appear to provide a detailed item-by-item tariff breakdown for Veltins in that section.

For year 2023,
$$
K_{\text{Umlagen}} = 2.86 \text{ ct/kWh}
$$
and the price equation for the gross electricity price can be written as:
$$
P_{\text{gross}} = ( P_{\text{net}} + K_{\text{Umlagen}} ) ( 1 + {\text{VAT}} )
$$

For the 2025 simulation, reconstruct a plausible gross electricity price for a German industrial brewery.

### **2. Electricity price components for 2025**

For a brewery in Germany, these are the components I would consider:

Component |	2023 (thesis)	| 2025 (standard industrial comparison)
--- | --- | ---
Konzessionsabgabe	| 0.11	| 0.11
KWKG	| 0.36	| 0.277
§19 StromNEV / special grid-use surcharge	| 0.26	| 0.05*
Offshore	| 0.59	| 0.816
Electricity tax	| 1.54	| 2.05**
Total (ct/kWh)	| 2.86	| **~3.3**

The 2025 rates above are documented in industry publications summarising the statutory charges.


#### **The §19 surcharge is consumption-dependent**

The 1.558 ct/kWh rate is the standard LV A category, generally associated with consumption up to 1 million kWh per consumption point. Higher-consumption categories have different rates. A brewery's actual annual electricity consumption and qualifying status matter here. LV B (0.05 ct/kWh) applies to higher-consumption categories.


### **3. My recommended calculation for your simulation**

For a simplified, transparent, spot-price-based model, I would use:

$$ 
    
    p_t^{\mathrm{gross}} = \left( p_t^{\mathrm{spot}} + p^{\mathrm{fixed}} \right) (1+\mathrm{VAT}) 
$$\\[

where prices are in €/kWh, and:

$$
p^{\mathrm{fixed}} = p^{\mathrm{Stromsteuer}} +p^{\mathrm{KWKG}} +p^{\mathrm{Offshore}} +p^{\mathrm{Netznutzung}} +p^{\mathrm{Konzession}} 
$$

Using the LV B category and standard electricity tax:

$$
\boxed{ p_t^{\mathrm{gross}} = \left(p_t^{\mathrm{spot}}+3.3\right)\times1.19 }
$$
when $p_t^{\mathrm{spot}}+3.3 > 0$, $VAT$ is 0 otherwise. Here $p_t^{\mathrm{spot}}$ is the spot price in **ct/kWh**.

### **4. Sources**

- [BMWE – Electricity price composition](https://www.bundeswirtschaftsministerium.de/Redaktion/DE/FAQ/Energiepreise/strompreis-01.html?utm_source=chatgpt.com) – components of German electricity prices.
- [BMWE – Why different levies and charges exist](https://www.bundeswirtschaftsministerium.de/Redaktion/DE/FAQ/Energiepreise/strompreis-02.html?utm_source=chatgpt.com) – explanation of network charges, KWKG, §19 and offshore surcharge.
- [ISPEX – Statutory electricity charges for 2025](https://www.ispex.de/wp-content/uploads/2024/10/ISPEX-Umlagen-Abgaben-Steuer-Strom-2025.pdf?utm_source=chatgpt.com) – rates for 2025.
- [Enplify – Electricity ancillary charges 2025](https://www.enplify.de/storage/uploads/f1cfad16-f333-4913-8091-cd3db9c4defa/enp_Nebenkosten-2025_Netzentgelte-final_2025-01-07.pdf?utm_source=chatgpt.com) – rates and consumption categories.


*SOUNDS GOOD, NEED TO CHECK WITH THE REFERENCED GERMAN SOURCES FOR ACCURACY*


## Forecasting pipeline

The scripts under `experiments/MILP_MPC` forecast net German day-ahead prices
with XGBoost and skforecast's `ForecasterRecursive`. They use the existing
2023–2025 CSVs without modifying them. Install the project dependencies with
`uv sync`.

### Training and validation

From the repository root, run:

```bash
uv run python experiments/MILP_MPC/run_price_training.py
```

The runner prints its unique output directory. It samples 10 hyperparameter
configurations with a fixed seed, selects by mean MAE across the first two
windows, and checks the selected model on the third:

| Training through | Forecast-origin validation period |
|---|---|
| 31 March 2024 | April–June 2024 |
| 30 June 2024 | July–September 2024 |
| 30 September 2024 | October–December 2024 |

Each window includes daily 13:00 forecast origins whose complete D+2 and D+3
fall inside the validation period. The last few dates of each period are
therefore excluded. The model stays fixed within each window; its inputs
update at each origin. The runner reports MAE for each forecast day and
overall, 80% interval coverage, and lag-one error correlations for observed
errors and simulated paths. Both training and forecast MAE use the same
mean-absolute-error calculation on gross prices in EUR/MWh.

The first two windows provide out-of-sample residuals for the third-window
scenario check. After that check, residuals from all three windows calibrate
the 2025 monthly snapshots, which are trained only through the end of the
preceding month. These residuals come from earlier, differently trained
models and may not represent 2025 errors. Selection on the first two windows
can also make those residuals optimistic.

### Generating and evaluating scenarios

Use the directory printed by the training runner:

```bash
uv run python experiments/MILP_MPC/run_price_forecast.py \
  --training-run experiments/MILP_MPC/results/price_forecasting/<training-run> \
  --start 2025-01-01 --end 2025-12-28 --evaluate --plot
```

Omit `--end` for a single forecast, or omit `--evaluate` when realized
prices are unavailable. The 2025 CSV ends on 31 December, so 28 December is
the last origin for which both D+2 and D+3 can be evaluated completely.
For each origin, `scenarios.csv` contains UTC timestamps, a known-price flag,
and 10 gross EUR/kWh trajectories; `probabilities.csv` gives equal
probabilities. The known segment starts at 13:00 and extends through the end
of D+1; the remaining segment covers D+2 and D+3. This known segment is not
necessarily 24 elapsed hours. `evaluation.csv` and
`evaluation_metrics.json` are produced only with `--evaluate`.
With `--plot` (which requires `--evaluate`), the runner also saves
`monthly_mae_by_lead_day.png` and `monthly_coverage_by_lead_day.png`. These
show monthly MAE in gross EUR/MWh and empirical 80% interval coverage,
respectively, split by D+2 and D+3. Month and lead-day groupings use
Europe/Berlin local dates.

The scenarios are independent draws from skforecast's recursive residual
bootstrap, not a reduced set of clustered paths. Residuals are sampled at
each step and the simulated values feed later price lags. This does not
guarantee realistic temporal dependence or interval coverage. In particular,
using multi-step out-of-sample errors in a recursive bootstrap can overstate
uncertainty; check the holdout coverage and correlation diagnostics before
using the paths for decisions. A 10-path empirical 80% interval is coarse.

### Future Work

- Currently, the predictor variables use mean of the trailing 24-hour for many features, instead try the values from the last day (D-1) directly.
- Implement a baseline for comparison, such as a naive forecast using the published D+1 prices.

### Availability, timestamps and assumptions

- Every forecast is made at **13:00 Europe/Berlin**, assuming D+1 prices have
  been published and the timestamped predictor observations through 13:00
  are available. Actual publication delays are not present in the CSVs and
  must be verified before operational use.
- Inputs are localized to Berlin with the repeated autumn hour ordered as
  supplied, then indexed in UTC. Calendar, weekend and NRW holiday features
  use Berlin-local time. Missing, non-finite, misaligned or non-hourly inputs
  are rejected.
- For each forecast origin, every non-German-price predictor contributes its
  latest value and its trailing 24-hour mean. The published D+1 prices and
  historical German-price lags are also used. Future realized weather,
  generation, load, neighboring prices and German prices are never supplied
  as future predictors. Historical training rows alternate between D+2 and
  D+3 origins to expose the model to both lead times.
- For the 24 D+1 hourly price features, the two autumn 02:00 prices are
  averaged and a missing spring 02:00 is interpolated. The actual published
  prices and the recursive price history retain both distinct UTC hours.
- Gross prices use the provisional formula above: add 0.033 EUR/kWh to net
  EUR/kWh, then apply 19% VAT only if the subtotal is positive. Rates and the
  assumed publication time are configurable; the tariff assumptions still
  need verification against the German sources.

Before creating a run, both runners require (1) the committed DVC tracking file
to match the local data according to `dvc status`, and (2) the forecasting
module and both runner scripts to have no staged, unstaged, or untracked
changes. If either check fails, the run stops with an error. The second check
also ensures the recorded Git commit identifies the executable forecasting
code. Use `--skip-gates` to bypass both checks; the run continues and logs the
current Git commit and available DVC tracking commit/output versions, which
are recorded in the manifest. With this option, uncommitted code or data may
not be represented by those commit references. Each run's `manifest.json`
contains only the current Git commit, the
commit that last changed the DVC tracking file, and the DVC output path and
version hash. A copy of the configuration is stored separately in the run
directory. `dvc status` checks local data against the DVC-tracked version; it
does not check that the DVC cache has been pushed to a remote. DVC must be
installed, as it is by the default `uv sync`. Only load trusted joblib
snapshots.

### Reading forecast coverage

The nominal target is the intended coverage level of a prediction interval:
for example, an 80% interval is designed to contain the actual price about
80% of the time. Empirical coverage is the observed fraction of evaluation
prices that fall inside that interval. Comparing the two indicates whether
the intervals are calibrated on the evaluated data; coverage below the target
suggests intervals are too narrow, while higher coverage may indicate wider
intervals than necessary.

## Oracle-backed synthetic scenarios for controller runs

The stochastic MPC controller does not currently call the trained forecaster
or the bootstrapping provider described above. It calls
[`forecasting/simulator.py`](../experiments/MILP_MPC/forecasting/simulator.py),
which makes controlled, oracle-backed perturbations of realized prices. This
is useful for testing the stochastic optimizer and controller, but is **not a
deployable forecast**: future realized prices form the baseline of the
unpublished scenario segment.

The controller loads the historical gross hourly price series once and calls
the simulator at 13:00 Europe/Berlin for each daily issue. It uses the latest
applicable issue vintage at startup, then reuses each vintage until the next
13:00 issue. The simulator returns hourly UTC-indexed values from 13:00 on
issue day D through the end of D+3, exclusive of the following midnight. For
a 13:00 issue, the common published-price prefix extends to midnight at the
start of D+2 (`published_until`); scenario variation is applied from D+2
through D+3. This boundary comes from
[`published_until()`](../experiments/MILP_MPC/forecasting/simulator.py), not
from an assumed fixed count of first-stage intervals. The reference CSV must
cover the complete vintage even when the FMU episode ends earlier.

For each unknown hour, every scenario path adds a stationary AR(1) Gaussian
error `e_t = phi * e_{t-1} + eps_t` to the realized gross price. The marginal
standard deviation is `mae_EUR_per_kWh * sqrt(pi/2)`, so the expected absolute
error before price flooring equals `mae_EUR_per_kWh`. `phi` (default 0.8,
`0 <= phi < 1`) sets the hour-to-hour persistence, so paths drift through
sustained high- or low-price periods instead of jittering hour by hour. The
MAE is an input for the error magnitude, not a measured forecast error. Paths
are independent of each other. Published hours receive no perturbation.

Scenario probabilities are equal unless scenario reduction is enabled (below).

**Optional scenario reduction.** With `reduction.enabled` set to `true`, the
simulator generates `generator.n_scenarios` paths (for example 500) and reduces
them to `reduction.n_representatives` weighted representatives. Representatives
come from a transport LP (`scipy`, HiGHS) with alternating weighted-mean
updates, so each representative's probability is the share of generated paths
it stands for. Reduction is pluggable into both the controller's simulator and
the forecaster in `run_price_forecast.py`. With reduction disabled, the
generator's paths are returned with equal probabilities.

The controller passes `price_basis="gross"` and zero surcharge and VAT, so
the simulator does not convert or re-tariff the gross historical prices.
`negative_price_policy` applies to the complete returned table, including
published prices: `floor_zero` logs and clips negative prices to zero, while
`reject` raises an error. When flooring is used, the FMU's reported operating
cost still uses the original historical endpoint prices, not the clipped
scenario input.

The controller's `price_simulation_config` points to a JSON file with two
blocks. `generator` holds `n_scenarios`, `seed`, `mae_EUR_per_kWh`, `phi`, and
`negative_price_policy`. `reduction` holds `enabled`, `n_representatives`,
`target_weights`, `restarts`, and `max_iter`. The default file is
[`config/price_simulation.json`](../experiments/MILP_MPC/config/price_simulation.json).
`run_price_forecast.py --simulation-config` reads the same file. It uses only
`n_scenarios`, `seed`, and `reduction`, because it bootstraps residuals rather
than applying the AR(1) error.

To inspect a configuration, run
`python plot_price_scenarios.py --start <date> --end <date> --prices <csv> --config <json>`
from `experiments/MILP_MPC`. It plots realised prices with the generated paths
and writes a PNG to `results/`. The window must extend past the published
boundary to show spread. Hours before it are identical across paths, so use an
`--end` at least two days after `--start`.

A deterministic issue-specific seed is derived from the configured seed and issue date; the
paths remain stable within that vintage and change at the next daily issue.
The output uses the same general shape as the forecasting provider—scenario
columns named `scenario_NNN` and a table with `scenario` and `probability`
columns—but the simulator is not a drop-in replacement for the forecaster.
It requires realized future prices and uses a different uncertainty method.
See the [stochastic controller documentation](./STOCHASTIC_COOLING_CONTROLLER.md)
for how the controller caches vintages, chooses the shared first stage, and
sets its optimization horizon.
