A **forecast-informed, rolling-horizon optimisation of brewery fermentation-tank cooling**, using the Veltins case study in von Hayn (2025) as the reference [1].

The goal is to reproduce the thesis's baseline methodology first, then introduce multi-day electricity-price forecasting as your main innovation. This can be subsequently extended to the model with two or more cooling tanks.

## Overview

### **1. Proposed project formulation**

**Working title**

*Cost-Optimal Scheduling of Brewery Fermentation Cooling using Multi-Day Electricity Price Forecasting*

**Main objective**

Develop and evaluate a forecasting-based optimisation framework that schedules fermentation-tank cooling to minimise electricity costs while respecting beer-temperature requirements and production deadlines.

**Fermentation-tank cooling**

Fermentation-tank cooling is a critical part of beer maturation (lagering), where beer is cooled after primary fermentation to promote yeast sedimentation, improve colloidal stability and refine flavour. Residual yeast converts diacetyl, formed via the α-acetolactate pathway, into less flavour-active compounds such as acetoin and 2,3-butanediol. Cooling also supports the precipitation of haze-forming protein–polyphenol complexes and natural carbonation during conditioning [2].

At Veltins, the thesis examines the main cooling phase (a phase in/after the beer maturation process represented in red with numerical label I in the image below) from **14.5°C to 2°C**, averaging **107 hours**. GT01 (a single fermentation tank) consumed **38,805 kWh** across its 2022 cooling cycles. Optimisation reduced energy use by only **1.1%**, but electricity costs by **12.7–14.5%** [1].

![Veltins tank temperature profile](docs/Adrian_translated_fig_7_3.jpg)

Literature estimates that fermentation and maturation account for **60–70% of a brewery's refrigeration capacity** [Needs citation]. (**Important:** This 60–70% figure refers to refrigeration capacity, not total brewery energy consumption.)


### **2. Methodology**

**Project design specs**

| Component             | Decision                                                                   |
| --------------------- | -------------------------------------------------------------------------- |
| Simulation period     | 01 Oct 2025 – 30 Sep 2026                                                  |
| Production schedule   | Reuse GT01's 2022 fermentation-cycle timings                               |
| Electricity price (+ scenarios) forecasting     | SARIMA, XGBoost, foundation models                                         |
| Baseline controller   | Rule-based MPC, following the thesis                                       |
| Proposed contribution | MILP-based MPC (could be stochastic optimisation)                                                            |
| Evaluation            | Compare costs, energy use, temperature constraints and deadline compliance |


**Project stages**

| Stage                   | Methodology                                                             | Purpose                                                                 |
| ----------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| 1. Process modelling    | Reconstruct the fermentation cooling model using thesis parameters.     | Represent tank temperature and cooling demand.                          |
| 2. Baseline simulation  | Simulate conventional continuous cooling from 14.5°C to 2°C.            | Establish reference energy consumption and costs.                       |
| 3. Price forecasting    | Develop electricity-price forecasting models for horizons of 2–7 days.  | Predict future electricity prices.                                      |
| 4. Optimisation         | Use forecasts to schedule cooling interruptions and operation.          | Minimise cooling costs subject to temperature and deadline constraints. |
| 5. Evaluation           | Compare conventional, day-ahead and multi-day forecast-based operation. | Quantify the benefits of longer forecasting horizons.                   |
| 6. Multi-tank extension | Extend the model to two tanks with coordinated cooling schedules.       | Investigate shared refrigeration capacity and scheduling conflicts.     |


> **Read the [mathematical formulation](docs/mathematical_formulation.md) for more details on the thermal process model and optimisation problem.**

### **3. Proposed experimental design**

For the single-tank model:

1. **Conventional operation:** Continuous cooling without considering electricity prices.
2. **Day-ahead optimisation:** Use next-day electricity prices, following the thesis methodology.
3. **Multi-day optimisation:** Use forecasts for 2, 3, 4, 5 and 7 days.
![Plan diagram](docs/mermaid-plan-diagram.png)
4. **Perfect-foresight benchmark:** Use actual future prices to estimate the theoretical benefit of perfect price information.

Cost savings, cooling energy consumption, deadline compliance, temperature constraints and forecast errors will be evaluated. For the two-tank extension, shared cooling capacity may be introduced and its impact on coordinated scheduling and overall cost savings can be investigated.

### 4. Tech stack

- **Programming language:** Python
- **Optimisation solver:** Pyomo (SCIP)
- **Forecasting models:** SARIMA, XGBoost, foundation models
- **Database:** PostgreSQL
- **Data Transformation:** dbt
- **Data handling:** Pandas, NumPy, scikit-learn
- **Simulation and modelling:** Custom Python scripts based on thesis parameters [1]
- Other python packages as required.

### 5. Practical aspects and potential drawbacks

- For one tank, the available flexibility appears small. If cooling needs 37–45 hours continuously within a 40–70 hour window, there are only 3–33 hours to move (see image below). When the RBMPC already selects the cheapest hours while enforcing daily progress, it may be close to the attainable optimum. An MILP cannot create more flexibility or better price information.

![Reference vs Optimized Durations](docs/ref_vs_opt_durations.png)

- An important aspect is to understand that it is not enough to just identify the cheapest hours for cooling; **one must identify the cheapest energy consumption hours**. These are different because cooling capacity does not change linearly with temperature; what this means is that it is ideal to find the cheapest hours for cooling at higher temperature levels (towards the start when the tank is warmer i.e, ~14–15°C) compared to lower temperature levels (towards the end when the tank is colder i.e, ~4–5°C).

> I should, maybe, frame the project as an empirical question rather than presume MILP wins: under what flexibility, forecast accuracy, and system-complexity conditions does MILP MPC materially outperform RBMPC? I want to start by testing a minimum availability of 3 days (72-hour) for the fermentation tank cooling.

# References

1. Adrian von Hayn, 2025. Dissertation: .
2. Elizabeth J. Lodolo, Johan L.F. Kock, Barry C. Axcell, Martin Brooks, The yeast Saccharomyces cerevisiae– the main character in beer brewing, FEMS Yeast Research, Volume 8, Issue 7, November 2008, Pages 1018–1036, https://doi.org/10.1111/j.1567-1364.2008.00433.x


# Considerations and Gotchas

- The project uses exact SI unit casing for naming variables and configuration fields, such as `initial_temperature_K`, `beer_heat_capacity_J_per_kg_K`, `ambient_temperatures_K`, and `heat_transfer_UA_W_per_K`.

- Following the legacy output, when the fmu temperature is recorded, ambient temperature and price are recorded at the interval-end timestamp; the ambient input used by the FMU during that interval comes from the preceding timestamp. Temperatures are in K, powers in W, price in EUR/kWh, interval energy in kWh and cost in EUR. Energy is approximated using the interval-end electric power. Cost uses the price at the **end** of each interval to match the legacy calculation, including at hourly price changes.

- The reference-cycle configuration uses ETAx's `relpath_scenarios` key for the scenario data directory. Despite the key's name, it can contain either a path relative to the experiment root or an absolute path.

- I used `RuleBased` in MILP-based controller as an ETAx integration interface, not because your optimizer is rule-based. Its name is misleading in this context. ETAx calls the parent class’s `predict()` at each FMU step; that method calls our controller’s control_rules() (RuleBased). In our implementation, that callback:

    - Checks the measured temperature every five minutes.
    - Calls the Pyomo MILP every hour and applies its first action.
    - Holds that action between solves, unless the target is reached.
    - So the scheduling decision is optimization-based; the surrounding logic includes rules for timing, stopping and fallback (MILPController).

- I could use `MathSolver`, a Pyomo-oriented MathSolver. But, I chose RuleBased because the current MathSolver expects its model from the environment, solves on every `predict()` call, and exits on a non-optimal solve. Our integration instead needs hourly solves, five-minute FMU steps and an explicit fallback. It’s a practical choice, not a requirement. I may consider adapting MathSolver in the future if needed.