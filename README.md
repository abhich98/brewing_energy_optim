# Energy optimisation of brewery fermentation-tank cooling

The project is building a **forecast-informed, rolling-horizon optimisation of brewery fermentation-tank cooling**, using the "Brauerei C. & A. Veltins" case study in von Hayn (2025) as the reference [1]. This includes a model-predictive control (MPC) framework that integrates forecasted electricity prices with the thermal dynamics of the fermentation tank (the *Gärtank*) to optimize cooling schedules.

In plain terms: the controller repeatedly decides when the tank's cooling system should run, so that the beer reaches its target temperature on time while using electricity in cheaper hours. Each decision is made with a mixed-integer linear programme (MILP) that predicts the tank temperature under several possible future price paths.

## Overview
**Beer**, the favorite beverage of many, is produced through a complex, multi-step process that involves mash preparation, fermentation, conditioning, and other stages before it reaches the consumer. Through these various stages, the raw materials go through varying temperature conditions that must be carefully controlled to ensure proper fermentation and product quality.

Fermentation-tank temperature control is a critical part of beer fermentation, maturation (lagering), and storage to promote yeast growth, sedimentation, refine and maintain beer flavour. **An intermediate stage includes energy-intensive cooling, which offers opportunities for energy optimisation.**

![Veltins tank temperature profile](docs/Adrian_translated_fig_7_3.jpg)

This figure with translated text shows the temperature profile of the Veltins fermentation tank as reported in von Hayn (2025) [1].

### The Main Cooling Phase
This project focuses on the **main cooling phase**, identified in the thesis by von Hayn (2025) [1] as the period after beer maturation where the temperature is actively reduced from **14.5°C to 2°C**. A single fermentation tank (GT01) consumed **38,805 kWh** across its 27 cooling cycles in the year 2022 and cooling cycles lasted 35-55 hours. But, depending on the operational strategy of the tank, the cooling process could be flexible, with a deadline (the tank must reach the target within the deadline) that is long enough to allow for strategic scheduling. This allows the brewery to shift cooling work into cheaper price periods, as long as the deadline is still met.

<!-- Optimisation reduced energy use by only **1.1%**, but electricity costs by **12.7–14.5%** [1]. -->

<mark> 
Germany offers dynamic electricity pricing and allows for demand-side flexibility in energy consumption. Knowledge of <b>future electricity prices</b> along with <b>model-predictive control</b> (MPC) strategies can enable breweries to optimize their cooling schedules and reduce electricity costs.
</mark>

![Gartank cycle 1 2022 plot with and without optimisation](docs/Gartank_cycle1_2022_plot_output.svg)

This simulated plot from von Hayn (2025) [1] shows the temperature trajectory a cooling cycle of the fermentation tank follows, both with and without optimisation. The optimized trajectory (bottom plot) avoiding peak price period is an output of rule-based model-predictive control (RBMPC) strategy applied to the cooling process. **A limitation of the implemented approach is that its price horizon is constrained by the available Day-Ahead (D+1) electricity prices, and cannot leverage multi-day forecasts.**

## A Forecast-Based Stochastic MILP-MPC Framework

<mark> 
This project investigates whether leveraging multi-day electricity price forecasts, beyond the available D+1 day-ahead prices, can reduce the electricity costs of fermentation-tank cooling in breweries.
</mark>

To this end, the project implements a **stochastic MPC** framework that incorporates multi-day electricity price forecasts into the optimization of brewery fermentation-tank cooling schedules. The diagram below illustrates the conceptual structure of this framework.
%% should try putting this more to the left below cooling curve.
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
    - minimises the expected electricity cost below. Here, $p_{s,t}$ is price in EUR/kWh, $v_{s,t}$ is applied power in kW and $\Delta t_t$ is time in seconds for each scenario $s$ and time step $t$. $\mathrm{EER}$ is the energy efficiency ratio.
    $$
    \sum_{s=0}^{S-1}\pi_s\sum_{t=0}^{N-1}
    p_{s,t}\frac{v_{s,t}\Delta t_t}{3600\,\mathrm{EER}}.
    $$

    
    
    - uses the **thermal model** and the **cooling power curve** as its constraints.

- **Thermal model (inside the MILP).** Forward-Euler discretisation of the tank temperature dynamics, describing how the tank temperature changes. Cooling removes heat, and heat leaks in from the warmer surroundings, which is modelled as a linear exchange with the ambient temperature, following von Hayn (2025) [1]. It is a prediction model and is not checked against the FMU's internal workings [see STOCHASTIC_COOLING_MILP.md](docs/STOCHASTIC_COOLING_MILP.md).
- **Cooling power curve.** The empirical cooling capacity $q(T)$ as a function of tank temperature, i.e., the amount of cooling power the system can deliver at each tank temperature. The optimiser uses this curve as a limit on how much cooling it can schedule.
- **Production deadline and target.** The tank must reach the target temperature by the production deadline. If the deadline falls within the planning window, the optimiser must reach the target by then. If the deadline falls outside the planning window, the controller sets an intermediate milestone for the optimiser following a curve. Meeting a milestone does not guarantee that the deadline can still be met. **The run/episode stops once the final temperature is at or below the target**.
- **Cooling ON / OFF schedule.** The binary plan from the MILP. The controller carries out only the hours (the first-stage window where the prices are known) that all scenarios share. Later hours are predictions and are re-planned later.
- **Simulate one (few) time step(s).** The plant (the FMU simulation) advances by a short time step using the chosen action. The controller checks the state after each step.
- **Current tank temperature.** The measured temperature from the FMU. It is the start state for the next solve and is compared with the prediction to decide whether to re-solve.

## Experiments and Results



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