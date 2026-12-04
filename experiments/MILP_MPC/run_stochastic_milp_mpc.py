"""Run the stochastic SCIP controller against the Gärtank FMU."""

from pathlib import Path

from eta_utility import get_logger, log_add_filehandler
from eta_utility.eta_x import ETAx


def main() -> None:
    """Run one configured stochastic MPC experiment."""
    get_logger(log_format="logname")
    run_name = "stochastic_milp_mpc"
    experiment = ETAx(
        root_path=Path(__file__).resolve().parent,
        config_name=f"{run_name}.json",
        relpath_config="config",
        config_overwrite={"settings": {"episode_duration": 3600}},
    )
    experiment.prepare_run(series_name="gartank", run_name=run_name)
    log_add_filehandler(
        str(experiment.config_run.path_results / "gartank" / f"{run_name}_Simulation-Logger.log"),
        level=1,
    )
    experiment.play(series_name="gartank", run_name=run_name)


if __name__ == "__main__":
    main()
