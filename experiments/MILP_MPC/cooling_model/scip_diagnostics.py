"""Optional temporary diagnostics for stochastic SCIP solves."""

from __future__ import annotations

import csv
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .stochastic_milp import StochasticCoolingConfig

if TYPE_CHECKING:
    from pyscipopt.scip import Solution

    from .stochastic_milp_scip import SCIPCoolingModel


class SCIPDiagnostics:
    """Write prices and solution trajectories to a per-solve temporary directory."""

    def __init__(self, config: StochasticCoolingConfig) -> None:
        self.config = config
        self.path = Path(tempfile.mkdtemp(prefix="stochastic-scip-"))

    def write_inputs(self) -> None:
        """Save solver inputs and the price of every scenario interval."""
        self.write_status("inputs", asdict(self.config))
        with (self.path / "prices.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["scenario", "probability", "mpc_interval", "elapsed_start_s",
                             "duration_s", "first_stage", "price_EUR_per_kWh"])
            for scenario, prices in enumerate(self.config.prices_EUR_per_kWh):
                elapsed = 0.0
                for interval, (price, duration) in enumerate(
                    zip(prices, self.config.physical.interval_durations_s)
                ):
                    writer.writerow([scenario, self.config.probabilities[scenario], interval, elapsed,
                                     duration, interval < self.config.first_stage_intervals, price])
                    elapsed += duration

    def trajectory(self, model: SCIPCoolingModel, solution: Solution) -> list[dict[str, object]]:
        """Capture a candidate before SCIP frees or transforms it."""
        durations = self.config.physical.interval_durations_s
        rows: list[dict[str, object]] = []
        for scenario, prices in enumerate(self.config.prices_EUR_per_kWh):
            elapsed = 0.0
            for interval, duration in enumerate(durations):
                row: dict[str, object] = {
                    "scenario": scenario,
                    "probability": self.config.probabilities[scenario],
                    "mpc_interval": interval,
                    "elapsed_start_s": elapsed,
                    "duration_s": duration,
                    "first_stage": interval < self.config.first_stage_intervals,
                    "price_EUR_per_kWh": prices[interval],
                    "temperature_start_K": model.problem.getSolVal(solution, model.temperature_K[scenario, interval]),
                    "temperature_end_K": model.problem.getSolVal(solution, model.temperature_K[scenario, interval + 1]),
                    "cooling_on": model.problem.getSolVal(solution, model.cooling_on[scenario, interval]),
                    "capacity_kW": model.problem.getSolVal(solution, model.capacity_kW[scenario, interval]),
                    "thermal_power_kW": model.problem.getSolVal(solution, model.power_kW[scenario, interval]),
                    "witness_start": (
                        model.problem.getSolVal(solution, model.witness[scenario, interval])
                        if (scenario, interval) in model.witness else None
                    ),
                    "witness_end": (
                        model.problem.getSolVal(solution, model.witness[scenario, interval + 1])
                        if (scenario, interval + 1) in model.witness else None
                    ),
                }
                for point in range(len(self.config.physical.temperature_breakpoints_K)):
                    row[f"weight_{point}"] = model.problem.getSolVal(
                        solution, model.weights[scenario, interval, point]
                    )
                if model.segments:
                    for segment in range(len(self.config.physical.temperature_breakpoints_K) - 1):
                        row[f"segment_{segment}"] = model.problem.getSolVal(
                            solution, model.segments[scenario, interval, segment]
                        )
                rows.append(row)
                elapsed += duration
        return rows

    def write_trajectory(self, name: str, rows: list[dict[str, object]], title: str) -> None:
        """Save a readable trajectory and a labeled price/solution plot."""
        with (self.path / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        figure = Figure(figsize=(12, 9), constrained_layout=True)
        FigureCanvasAgg(figure)
        axes = figure.subplots(3, 1, sharex=True)
        for scenario in range(len(self.config.probabilities)):
            data = [row for row in rows if row["scenario"] == scenario]
            starts = [float(row["elapsed_start_s"]) / 3600 for row in data]
            end = (float(data[-1]["elapsed_start_s"]) + float(data[-1]["duration_s"])) / 3600
            times = [*starts, end]
            label = f"Scenario {scenario:03d}"
            prices = [float(row["price_EUR_per_kWh"]) for row in data]
            actions = [float(row["cooling_on"]) for row in data]
            temperatures = [float(row["temperature_start_K"]) for row in data]
            axes[0].stairs(prices, times, label=label)
            axes[1].plot(times, [*temperatures, float(data[-1]["temperature_end_K"])], label=label)
            axes[2].stairs(actions, times, label=label)
        for axis in axes:
            axis.grid(True, alpha=0.25)
            boundary = sum(self.config.physical.interval_durations_s[:self.config.first_stage_intervals]) / 3600
            axis.axvline(boundary, color="grey", linestyle="--", linewidth=1)
        axes[0].set_ylabel("Price (EUR/kWh)")
        axes[1].set_ylabel("Temperature (K)")
        axes[2].set_ylabel("Cooling on")
        axes[2].set_xlabel("Hours from optimization start")
        axes[0].legend(fontsize="small", ncol=2)
        figure.suptitle(title)
        figure.savefig(self.path / f"{name}.png")

    def write_status(self, name: str, status: dict[str, object]) -> None:
        """Record availability and acceptance without inventing a solution."""
        (self.path / f"{name}.json").write_text(
            json.dumps(status, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
