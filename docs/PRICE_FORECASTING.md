## Gross price basis

- **Thesis (2023):** gross price = ENTSO-E day-ahead net price plus levies, with levies of 2.86 ct/kWh (von Hayn, Sections 2.3.1.3 and 8.1.1.2).
- **2025 assumption:** add a fixed 0.033 EUR/kWh of levies and taxes, then apply 19% VAT only if the subtotal is positive.

$$
p^{\mathrm{gross}} =
\begin{cases}
(p^{\mathrm{net}} + 0.033)\times 1.19 & \text{if } p^{\mathrm{net}} + 0.033 > 0 \\
p^{\mathrm{net}} + 0.033 & \text{otherwise}
\end{cases}
$$

2025 levy components for a German industrial brewery (ct/kWh, standard comparison):

- Konzessionsabgabe: 0.11
- KWKG: 0.277
- §19 StromNEV surcharge: 0.05 (LV B, assumed; depends on consumption category)
- Offshore: 0.816
- Electricity tax: 2.05
- **Total: about 3.3** (the thesis's 2023 total was 2.86)

Verify these rates against:

- [BMWE – Electricity price composition](https://www.bundeswirtschaftsministerium.de/Redaktion/DE/FAQ/Energiepreise/strompreis-01.html)
- [BMWE – Levies and charges](https://www.bundeswirtschaftsministerium.de/Redaktion/DE/FAQ/Energiepreise/strompreis-02.html)
- [ISPEX – Statutory electricity charges 2025](https://www.ispex.de/wp-content/uploads/2024/10/ISPEX-Umlagen-Abgaben-Steuer-Strom-2025.pdf)
- [Enplify – Electricity ancillary charges 2025](https://www.enplify.de/storage/uploads/f1cfad16-f333-4913-8091-cd3db9c4defa/enp_Nebenkosten-2025_Netzentgelte-final_2025-01-07.pdf)


## Forecasting pipeline

- **Model:** direct XGBoost regressor (`forecasting/model.py`) on long-format rows, forecasting net German day-ahead prices.
- **Data:** existing 2023–2025 CSVs, read without modification.
- **Setup:** `uv sync`.

### Training and validation

```bash
uv run python experiments/MILP_MPC/run_price_training.py
```

- Samples 10 hyperparameter configurations with a fixed seed.
- Selects by mean MAE on the first two windows; checks the selected model on the third.
- Windows:

| Training through | Validation origins |
|---|---|
| 31 March 2024 | April–June 2024 |
| 30 June 2024 | July–September 2024 |
| 30 September 2024 | October–December 2024 |

- Origins are daily 13:00 forecasts whose full D+2 and D+3 fall inside the validation period, so the last few dates of each period are excluded.
- The model is fixed within a window; its inputs update at each origin.
- Reports per-day and overall MAE (gross EUR/MWh), 80% interval coverage, and lag-one error correlations.
- Residuals from the first two windows check the third. Residuals from all three windows then calibrate the 2025 monthly snapshots, each trained only through the end of the preceding month.
- Caveat: these residuals come from earlier models and may not match 2025 errors. Selecting on the first two windows may also make them optimistic.

### Generating and evaluating scenarios

```bash
uv run python experiments/MILP_MPC/run_price_forecast.py \
  --training-run experiments/MILP_MPC/results/price_forecasting/<training-run> \
  --start 2025-01-01 --end 2025-12-28 --evaluate --plot
```

- Omit `--end` for a single forecast; omit `--evaluate` when realized prices are unavailable.
- The last complete origin in 2025 is 28 December (D+3 must fall inside the CSV).
- Per origin:
  - `scenarios.csv`: UTC timestamps, a known-price flag, and 10 gross EUR/kWh paths.
  - `probabilities.csv`: equal probabilities.
- Known segment: 13:00 through the end of D+1. This is not necessarily 24 elapsed hours.
- With `--evaluate`: `evaluation.csv` and `evaluation_metrics.json`.
- With `--plot` (requires `--evaluate`): `monthly_mae_by_lead_day.png` and `monthly_coverage_by_lead_day.png`, split by D+2 and D+3, grouped by Europe/Berlin local month.
- Scenarios are residual bootstrap paths: each scenario adds one historical origin's out-of-sample error path (D+2 and D+3) to the point forecast.
  - Errors stay correlated within a path, since they come from the same origin.
  - Errors come from earlier calibration origins, so they may not match 2025 error levels.
  - Check holdout coverage and correlation diagnostics before using the paths for decisions.
  - With 10 paths, the empirical 80% interval is coarse.

### Holdout results (Oct–Dec 2024)

- Model trained through 30 September 2024.
- 89 origins, 4,274 hours.
- Overall MAE: 27.3 EUR/MWh (0.027 EUR/kWh); D+2 26.2, D+3 28.4.
- Naive D+1 baseline: 51.9 EUR/MWh.
- 80% interval coverage: 76%.
- Lag-one error autocorrelation: 0.66.
- 2025 errors are not yet measured.

### Assumptions

- **Forecast time:** 13:00 Europe/Berlin, assuming D+1 prices are published and predictor observations through 13:00 are available.
  - Publication delays are not in the CSVs; verify before operational use.
- **Timestamps:** inputs are localized to Berlin (repeated autumn hour kept in supplied order), then indexed in UTC.
  - Calendar, weekend, and NRW holiday features use Berlin-local time.
  - Missing, non-finite, misaligned, or non-hourly inputs are rejected.
- **Predictors:**
  - Non-German-price features: latest value and trailing 24-hour mean.
  - Also used: published D+1 prices and historical German-price lags.
  - Never used: future realized weather, generation, load, neighboring prices, or German prices.
- **Lead times:** training rows alternate between D+2 and D+3 origins.
- **DST:** the two autumn 02:00 prices are averaged for the 24 D+1 features; a missing spring 02:00 is interpolated. Published prices and recursive history keep distinct UTC hours.
- **Tariff:** gross prices use the provisional formula in the gross price basis section. Rates and publication time are configurable.

### Reproducibility gates

Both runners check these before creating a run and stop on failure:

- `dvc status` shows the committed DVC tracking file matches the local data.
- The forecasting module and both runner scripts have no staged, unstaged, or untracked changes.

Options and limits:

- `--skip-gates` bypasses both checks. The run logs the current Git commit and DVC versions. Uncommitted code or data may not be reflected in those references.
- `manifest.json` records the current Git commit, the commit that last changed the DVC tracking file, and the DVC output path and hash.
- A copy of the configuration is stored in the run directory.
- `dvc status` does not confirm the DVC cache has been pushed to a remote.
- DVC is installed by `uv sync`.
- Load only trusted joblib snapshots.

### Reading forecast coverage

- **Nominal target:** the intended interval coverage (for example, 80%).
- **Empirical coverage:** the observed fraction of prices inside the interval.
- Coverage below target: intervals are too narrow.
- Coverage above target: intervals may be wider than needed.

## Controller scenario sources

`price_scenario_source` in `config/stochastic_milp_mpc.json` selects the source:

- `oracle` (default): [`forecasting/simulator.py`](../experiments/MILP_MPC/forecasting/simulator.py) perturbs realized prices. Useful for testing the optimizer; **not deployable**, because the unpublished segment is built from future realized prices.
- `forecaster`: the trained snapshot for the issue month. Requires `price_forecast_training_run`.

Relevant keys: `price_scenario_source`, `price_forecast_training_run`, `price_scenario_config` (JSON path or inline mapping).

### Scenario cache

- Issued daily at 13:00 Europe/Berlin. Each vintage is reused until the next issue.
- Output: hourly UTC index from 13:00 on day D through the end of D+3.
- The published prefix ends at midnight starting D+2 (`published_until()` in [simulator.py](../experiments/MILP_MPC/forecasting/simulator.py)). Variation applies from D+2 through D+3.
- The reference CSV must cover the full vintage, even if the FMU episode ends earlier.
- Forecaster snapshots must have a label matching the issue month and `cutoff_utc` at or before the issue origin.
- Negative prices (`negative_price_policy`):
  - `floor_zero`: clip to zero and log.
  - `reject`: raise an error.
  - Applies to the whole table, including published prices.

### Oracle simulator

- Adds a stationary AR(1) Gaussian error to each unknown hour: $e_t = \phi\, e_{t-1} + \varepsilon_t$.
- Marginal standard deviation: $\sigma = \mathrm{MAE}\sqrt{\pi/2}$, so the expected absolute error before flooring equals MAE.
- `phi` (default 0.8, $0 \le \phi < 1$) controls persistence, so paths drift through high or low periods.
- Paths are independent; published hours are not perturbed.
- The MAE is an input magnitude, not a measured forecast error.
- The controller passes `price_basis="gross"` with zero surcharge and VAT, so historical gross prices are not re-tariffed.
- FMU operating cost uses the original endpoint prices, not the clipped scenario input.

### Forecaster source

- Uses the trained snapshot for the issue month, with the same negative-price policy and reduction settings.
- `mae_EUR_per_kWh` and `phi` are unused.

### Scenario reduction

- With `reduction.enabled: true`, `generator.n_scenarios` paths are reduced to `reduction.n_representatives` weighted representatives.
- Method: transport LP (`scipy`, HiGHS) with alternating weighted-mean updates. Probabilities are the share of generated paths each representative stands for.
- With reduction disabled, paths keep equal probabilities.

### Configuration

The file in `price_scenario_config` has two blocks:

- `generator`: `n_scenarios`, `seed`, `mae_EUR_per_kWh`, `phi`, `negative_price_policy`.
- `reduction`: `enabled`, `n_representatives`, `target_weights`, `restarts`, `max_iter`.

The default file is [config/price_simulation.json](../experiments/MILP_MPC/config/price_simulation.json). The controller's current config is inline in [config/stochastic_milp_mpc.json](../experiments/MILP_MPC/config/stochastic_milp_mpc.json).

### Seed

- Issue-specific seed: configured seed plus the issue date ordinal.
- Paths are stable within a vintage and change at the next daily issue.
- The plot script uses the same seed derivation for both sources, so oracle plots changed relative to earlier runs.

### Plotting

Run from `experiments/MILP_MPC`:

```bash
python plot_price_scenarios.py --start <date> --end <date> --prices <csv> --config <json> [--source forecaster --training-run <dir>]
```

- Writes `results/price_scenarios_<source>_<start>_<end>.png`.
- Use `--end` at least two days after `--start`. Hours before the published boundary are identical across paths, so the window must extend past it to show spread.
- `--source forecaster` requires `--training-run`.

See the [stochastic controller documentation](./STOCHASTIC_COOLING_CONTROLLER.md) for vintage caching, the shared first stage, and the optimization horizon.
