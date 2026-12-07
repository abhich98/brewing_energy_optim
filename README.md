# Energy optimisation of brewery fermentation-tank cooling

The project is building a **forecast-informed, rolling-horizon optimisation of brewery fermentation-tank cooling**, using the "Brauerei C. & A. Veltins" case study in von Hayn (2025) as the reference [1]. This includes a model-predictive control (MPC) framework that integrates forecasted electricity prices with the thermal dynamics of the fermentation tank (the *Gärtank*) to optimize cooling schedules.

In plain terms: the controller repeatedly decides when the tank's cooling system should run, so that the beer reaches its target temperature on time while using electricity in cheaper hours. Each decision is made with a mixed-integer linear programme (MILP) that predicts the tank temperature under several possible future price paths.

## Overview
**Beer**, the favorite beverage of many, is produced through a complex, multi-step process that involves mash preparation, fermentation, conditioning, and other stages before it reaches the consumer. Through these various stages, the raw materials go through varying temperature conditions that must be carefully controlled to ensure proper fermentation and product quality.

Fermentation-tank temperature control is a critical part of beer fermentation, maturation (lagering), and storage to promote yeast growth, sedimentation, and to refine and maintain beer flavour. **An intermediate stage includes energy-intensive cooling, which offers opportunities for energy optimisation.**

![Veltins tank temperature profile](docs/Adrian_translated_fig_7_3.jpg)

This figure with translated text shows the temperature profile of the Veltins fermentation tank (Gartank) as reported in von Hayn (2025) [1].

### The Main Cooling Phase
This project focuses on the **main cooling phase**, identified in the thesis by von Hayn (2025) [1] as the period after beer maturation where the temperature is actively reduced from **14.5°C to 2°C**. A single fermentation tank (GT01) consumed **38,805 kWh** across its 27 cooling cycles in the year 2022 and cooling cycles lasted 35-55 hours. But, depending on the operational strategy of the tank, the cooling process could be flexible, with a deadline (the tank must reach the target within the deadline) that is long enough to allow for strategic scheduling. This allows the brewery to shift cooling work into cheaper price periods, as long as the deadline is still met.

<!-- Optimisation reduced energy use by only **1.1%**, but electricity costs by **12.7–14.5%** [1]. -->

<mark> 
Germany offers dynamic electricity pricing and allows for demand-side flexibility in energy consumption. Knowledge of <b>future electricity prices</b> along with <b>model-predictive control</b> (MPC) strategies can enable breweries to optimize their cooling schedules and reduce electricity costs.
</mark>

![Gartank cycle 1 2022 plot with and without optimisation](docs/Gartank_cycle1_2022_plot_output.svg)

This simulated plot from von Hayn (2025) [1] shows the temperature trajectory a cooling cycle of the fermentation tank follows, both with and without optimisation. The optimized trajectory (bottom plot) avoiding the peak price period is an output of a rule-based model-predictive control (RBMPC) strategy applied to the cooling process. **A limitation of the implemented approach is that its price horizon is constrained by the available Day-Ahead (D+1) electricity prices, and cannot leverage multi-day forecasts.**

## A Forecast-Based Stochastic MILP-MPC Framework

<mark> 
This project investigates whether leveraging multi-day electricity price forecasts, beyond the available D+1 day-ahead prices, can reduce the electricity costs of fermentation-tank cooling in breweries.
</mark> To this end, the project implements a **stochastic MPC** framework that incorporates multi-day electricity price forecasts into the optimization of brewery fermentation-tank cooling schedules. The diagram below illustrates the conceptual structure of this framework.

<!-- ![Conceptual brewery cooling MPC workflow](docs/mermaid-plan-diagram.png) -->

```mermaid
flowchart TD
    E["Cooling power curve"] --> F("MILP optimisation")
    %% should try putting this more to the left below cooling curve.
    G["Thermal model"] --> F
    C["Forecasted or simulated electricity prices"] --> D{"MPC controller"}
    B["Production deadline"] --> D
    D --> F
    F --> H["Cooling ON / OFF schedule"]
    %% may be this should go under the controller
    H --> I["Simulate one(few) time step(s)"]
    %% may be this should also go to the controller
    I --> A["Current tank temperature"]
    A --> G

    classDef blue fill:#022889,stroke:#f7f8fc,stroke-width:2px
    class F blue
    class D blue
```


- **Forecasted or simulated prices.** Electricity prices for the next day (D+1) are published before 13:00 each day, so they are treated as known. Prices for the two following days (D+2 and D+3) are unknown. They are represented by a few possible price scenarios, each with a probability. For experiments, these scenarios can be simulated to control the level of uncertainty [see PRICE_FORECASTING.md](docs/PRICE_FORECASTING.md).

- **MPC controller.** The controller, a closed-loop supervisor, runs the FMU cooling tank simulation and solves the MILP at each planning step to obtain the *optimal* cooling ON/OFF schedule. 
    - builds the horizon from the price vintage (D+1 known, D+2/D+3 scenarios);
    - If the deadline falls outside the planning horizon, it sets an *intermediate temperature milestone* instead of the final target.
    - passes the measured tank temperature and the price vintage to the optimiser; applies the optimiser's first-stage action.
    - re-plans when the tank temperature drifts from the prediction, when new prices arrive, or after a set number of hours.
    builds the horizon from the price vintage (D+1 known, D+2/D+3 scenarios), capped by the deadline;

- **MILP optimisation (two-stage stochastic).** The MILP (Mixed-Integer Linear Programming) optimiser chooses when cooling is on or off to minimise the expected electricity cost across all scenarios. The first $K$ hours (the first-stage decisions) of the plan are the same in every scenario since the prices for these hours are known. Later hours (the second-stage decisions) can differ by scenario.
    - uses the **thermal model** and the **cooling power curve** as its constraints.
    - minimises the expected electricity cost below. Here, $p_{s,t}$ is price in EUR/kWh, $v_{s,t}$ is applied power in kW and $\Delta t_t$ is time in seconds for each scenario $s$ and time step $t$. $\mathrm{EER}$ is the energy efficiency ratio.
    
    $$
    \sum_{s=0}^{S-1}\pi_s\sum_{t=0}^{N-1}
    p_{s,t}\frac{v_{s,t}\Delta t_t}{3600\,\mathrm{EER}}.
    $$

- **Thermal model (inside the MILP).** Forward-Euler discretisation of the tank temperature dynamics, describing how the tank temperature changes. Cooling removes heat, and heat leaks in from the warmer surroundings, which is modelled as a linear exchange with the ambient temperature, following von Hayn (2025) [1]. It is a prediction model and is not checked against the FMU's internal workings [see STOCHASTIC_COOLING_MILP.md](docs/STOCHASTIC_COOLING_MILP.md).
- **Cooling power curve.** The empirical cooling capacity $q(T)$ as a function of tank temperature, i.e., the amount of cooling power the system can deliver at each tank temperature. The optimiser uses this curve as a limit on how much cooling it can schedule.
- **Production deadline and target.** The tank must reach the target temperature by the production deadline. If the deadline falls within the planning window, the optimiser must reach the target by then. If the deadline falls outside the planning window, the controller sets an intermediate milestone for the optimiser following a curve. Meeting a milestone does not guarantee that the deadline can still be met. **The run/episode stops once the final temperature is at or below the target**.
- **Cooling ON / OFF schedule.** The binary plan from the MILP. The controller carries out only the hours (the first-stage window where the prices are known) that all scenarios share. Later hours are predictions and are re-planned later.
- **Simulate one (few) time step(s).** The plant (the FMU simulation) advances by a short time step using the chosen action. The controller checks the state after each step.
- **Current tank temperature.** The measured temperature from the FMU. It is the start state for the next solve and is compared with the prediction to decide whether to re-solve.

## Experiments and Results
The project uses the **Rule-Based MPC (RBMPC)** from von Hayn (2025) [1] for comparison with the stochastic cooling MILP controller. The data, code, and FMU files were downloaded from the TU Darmstadt data repository: [link](https://tudatalib.ulb.tu-darmstadt.de/items/1c2145d5-70e1-4125-8b83-6fece3867bad). The dissertation provides and analyzes data from 2022-2024.

**The current project evaluates the performance of the stochastic cooling MILP controller using data from the year 2025.** To this end, I ran the RBMPC and the stochastic cooling MILP controller on the 2025 data.

> **NOTE**: The performance comparison of RBMPC and this project's stochastic cooling MILP controller may not be completely fair, as the rule-based controller incorporates multiple constraints and heuristics that are not present in the stochastic cooling MILP controller. The project does not claim improvement over RBMPC.

### Cooling cycles at Veltins (2022)
![Cooling cycle durations (time from start to deadline) at Veltins in 2022](docs/ref_vs_opt_durations.png)

In this figure, the histogram on the left shows the actual elapsed time (in hours) between the tank temperature reaching 14.5°C and reaching 2°C during the main cooling phase of fermentation tank GT01 at Veltins in 2022. The durations range from 34 to 57 hours. For example, cycle 8 took 55.25 hours, while cycle 24 took only 34 hours. The cycle-to-cycle variations could be either from operational interruptions, differences in initial conditions, or other production factors. **The histogram on the right** shows the imagined/**possible cycle durations**, with deadline extended based on production flexibility considering tank emptying, cleaning, and other operational constraints that follow the main cooling phase [1].

The same start and deadlines are mapped to the 2025 data (electricity prices) to evaluate the stochastic cooling MILP controller in this project.

### 2025 Electricity Prices and Price Scenarios

The 2025 gross-price series was created from net ENTSO-E day-ahead prices by
adding a fixed €0.033/kWh for taxes and levies, then applying 19% VAT when the
subtotal is positive. These are provisional industrial tariff assumptions.

For controller experiments with simulated price scenarios, the scenario simulator uses realized gross prices
as its baseline (so these are oracle-backed simulations, not deployable
forecasts). It keeps published prices unchanged and adds correlated Gaussian
AR(1) errors to the unknown D+2/D+3 hours. The MAE controls the error magnitude,
while the AR(1) coefficient controls how errors persist between hours. In the
example plot below, 500 paths are reduced to five weighted scenarios; the plot was simulated using an
MAE of 0.05 EUR/kWh.

![Realized prices and five simulated price scenarios, with MAE 0.05 EUR/kWh](docs/price_scenarios_MAE05.png)

For controller experiments with forecasted prices, the scenarios come from a **trained XGBoost** day-ahead price forecaster. The forecaster was trained on net German day-ahead prices, weather data, prices from adjacent markets, and calendar features starting from February 2023. The plot below is generated using a forecaster model, which was trained through 30 September 2024 and validated on a holdout of 89 daily 13:00 origins from October to December 2024 (4274 hours). On this holdout, the mean absolute error for gross prices is **27.3 EUR/MWh** (0.027 EUR/kWh) overall, 26.2 EUR/MWh for D+2 and 28.4 EUR/MWh for D+3. A naive baseline that repeats the D+1 price gives 51.9 EUR/MWh.

![Forecasted prices and five simulated price scenarios](docs/price_scenarios_forecaster.png)

See [Price Forecasting](docs/PRICE_FORECASTING.md) for the calculation,
assumptions, and scenario-generation details.

### Gartank (fermentation tank) experiments with 2025 Data (26 cooling cycles)

The following table shows the costs incurred for the 26 cooling cycles at Gartank with the 2025 electricity prices. One cycle was discarded as it was not reproducible. The **reference cost** corresponds to the baseline scenario without optimization and the **optimized cost** corresponds to the scenario with the applied controller and *possible cycle duration* adjustments. **MAE refers to the mean absolute error used in the price scenario simulations** for the periods when the prices are unknown (D+2/D+3 hours). The MAE of 0.03 is a conservative choice based on the expected accuracy of a day-ahead price forecaster from my personal experience and online blogs [3]. Since RBMPC does not rely on future price forecasts, its MAE is marked as NA.

| Controller | MAE (EUR/kWh) (D+2/D+3) <br> of price scenario generator | Reference Cost (EUR) | Optimized Cost (EUR) | Reduction % | Energy Consumption (kWh, reference/optimized) |
|------------|------------|---------------|----------------|----------------|----------------|
| RBMPC [1] | NA | 5536.01 | 4553.91 | 17.7 | 37381 / 37028 |
| **Stochastic Cooling MILP Controller** | 0.03 | 5523.15* | 4508.50 | 18.4 | 37315* / 37500 |

The Rule-Based MPC (RBMPC) controller, as expected, already performs well, achieving a significant cost reduction even without knowledge of future unpublished prices. The Stochastic Cooling MILP Controller managed to match and slightly outperform the RBMPC, using the stochastic cost optimization approach to account for the uncertainty in future electricity prices. But, in this experiment, the effectiveness of the latter approach is limited because of the cycle durations. <mark>On a given day D at 13:00, the controller has access to published prices until the end of D+1, and forecasted/simulated prices D+2 and D+3, which in total add up to 35+48=**83** (published + forecasted) hours. But, as can be seen in the histogram of cycle durations, many cycles are shorter than this horizon, limiting the potential benefit of the stochastic optimization.</mark>

**The small difference in reference costs and energy consumption between the two controllers could be due to differences in implementation or to differences in how the attainment of target temperatures is handled.*
<!-- Total;2025;opt;142.57172736047738;37500.84051487707;4508.502387944869
Total;2025;ref;149.67325198291638;37315.9064626336;5523.154984918766 -->

### Gartank (fermentation tank) experiments with a minimum of 72 hours cooling duration

In the spirit of identifying actions that can reduce the costs and benefit from stochastic optimization, the cooling cycles were modified to have a minimum duration of 72 hours. This ensures that the stochastic optimization has a longer horizon to work with, potentially increasing its effectiveness compared to the original experiment with shorter cycles.

![Cycle Durations with Minimum 72 Hours](docs/ref_vs_min72_durations.png)

| Controller | MAE (EUR/kWh) (D+2/D+3) <br> of price scenario generator | Reference Cost (EUR) | Optimized Cost (EUR) | Reduction % | Energy Consumption (kWh, reference/optimized) |
|------------|------------|---------------|----------------|----------------|----------------|
| RBMPC [1] | NA | 5536.01 | 4478.62 | 19.1 | 37381 / 37426 |
| **Stochastic Cooling MILP Controller <br> with price simulation** | 0.03 | 5523.15 | 4158.21 | **24.7** | 37315 / 37526 |
| **Stochastic Cooling MILP Controller <br> with price forecasts** | 0.02 | 5523.15 | 4083.49 | **26.1** | 37315 / 37523 |

<!-- Total;2025;opt;142.8867028037383;37526.20205781037;4158.21055425639
Total;2025;ref;149.67325198291638;37315.9064626336;5523.154984918766 -->

<!-- Total;2025;opt;142.9236586275021;37523.95825545542;4083.490122147369
Total;2025;ref;149.67325198291638;37315.9064626336;5523.154984918766 -->

With the 72-hour minimum, stochastic controller in both variants outperform RBMPC. The controller with simulated prices reduces cost by 24.7% (EUR 4158.21 optimized vs 5523.15 reference), and the controller with forecast prices reduces it by 26.1% (EUR 4083.49). Against RBMPC's 19.1% reduction, these are gains of 5.6 and 7.0 percentage points, or about EUR 320 and EUR 395 less optimized cost. Longer cycles let the optimizer use more of the 83-hour price horizon, which the shorter cycles in the previous experiment left largely unused. The forecast-based controller peforming comparably or slightly better to the simulated one is also indicative of the forecaster's accuracy and its reliability in capturing future price trends. Both stochastic experiments consume slightly more energy than the reference (about 37,523 to 37,526 kWh vs 37,315 kWh), so the savings come mainly from shifting cooling to lower-price hours rather than from reducing consumption. 

As described above, in the experiment with simulated price scenarios, MAE is the input parameter of the scenario generator but in the forecast experiment, MAE is the forecaster's realized error over 2025 (20.4 EUR/MWh, or 0.020 EUR/kWh). This is lower than the 0.03 EUR/kWh assumed for the simulation, so the simulated scenarios are wider than the forecaster's typical error. A sensitivity analysis over the MAE and the number of scenarios may still be needed to assess how robust the observed gains are.

## Future Work

- Investigate the impact of uncertainty in electricity prices on the performance of the stochastic cooling MILP controller. The uncertainty in price forecasts is modelled using MAE (Mean Absolute Error).
- Benchmark the time consumed by the stochastic cooling MILP controller to evaluate its computational efficiency.

## Installation details

On Linux x86-64, `uv` installs the CPU build of PyTorch. The project pins `marshmallow` and `polars` to versions compatible with the weather dependencies used by the current `eta_utility` installation.

The bundled FMU includes a Linux binary as well as a Windows binary.

## Important documentation

- PLANS [1](PLAN.md) and [2](docs/PLAN2.md) 
- [Cooling Model](docs/COOLING_MILP.md)
- [Stochastic Cooling MILP](docs/STOCHASTIC_COOLING_MILP.md)
- [Stochastic Cooling Controller](docs/STOCHASTIC_COOLING_CONTROLLER.md)
- [Price Forecasting](docs/PRICE_FORECASTING.md)


# References

1. Adrian von Hayn, 2025. Dissertation: Regelbasierte Energiekostenoptimierung industrieller Kälteversorgungssysteme durch Reaktion auf volatile Strompreise am Beispiel des Brauprozesses.
2. Elizabeth J. Lodolo, Johan L.F. Kock, Barry C. Axcell, Martin Brooks, The yeast Saccharomyces cerevisiae– the main character in beer brewing, FEMS Yeast Research, Volume 8, Issue 7, November 2008, Pages 1018–1036, https://doi.org/10.1111/j.1567-1364.2008.00433.x
3. https://www.electricitymaps.com/resources/case-studies/re-twin-energy-measures-how-much-a-better-day-ahead-forecast-is-worth-to-a-battery