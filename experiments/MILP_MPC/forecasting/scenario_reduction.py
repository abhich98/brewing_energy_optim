"""Weighted scenario reduction for price trajectories.

Many equally probable paths are reduced to a few representative paths with
prescribed weights. Each source path's probability is split across
representatives by a transport LP that minimizes squared distance. The
representatives are then updated to the weighted means of their assigned mass,
and the two steps alternate until the transport cost stops decreasing.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog


LOG = logging.getLogger(__name__)

REDUCTION_KEYS = {"enabled", "n_representatives", "target_weights", "restarts", "max_iter"}
CONFIG_KEYS = {"generator", "reduction"}
GENERATOR_KEYS = {"n_scenarios", "seed", "mae_EUR_per_kWh", "phi", "negative_price_policy"}


def reduce_scenarios(
    scenarios: pd.DataFrame,
    probabilities: pd.DataFrame,
    n_representatives: int,
    *,
    target_weights: np.ndarray | list[float] | None = None,
    seed: int = 0,
    restarts: int = 3,
    max_iter: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reduce weighted scenario paths to weighted representative paths.

    Args:
        scenarios: Hourly paths, one column per source scenario.
        probabilities: Table with ``scenario`` and ``probability`` columns for
            the source scenarios. Probabilities must sum to one.
        n_representatives: Number of output paths.
        target_weights: Positive output weights summing to one. Defaults to equal weights.
        seed: Seed for the random initial representatives.
        restarts: Number of seeded initializations; the lowest-cost result is kept.
        max_iter: Maximum number of transport and update iterations per restart.

    Returns:
        Representative paths named ``scenario_000`` onward, and a probability
        table with the target weights.
    """
    names = list(scenarios.columns)
    source = probabilities.set_index("scenario")["probability"].reindex(names)
    if source.isna().any():
        raise ValueError("Every scenario column needs a probability.")
    source_weights = source.to_numpy(dtype=float)
    if not np.isfinite(source_weights).all() or (source_weights < 0).any():
        raise ValueError("Source probabilities must be finite and nonnegative.")
    if not np.isclose(source_weights.sum(), 1.0):
        raise ValueError("Source probabilities must sum to one.")

    n_sources = len(names)
    if isinstance(n_representatives, bool) or not isinstance(n_representatives, int):
        raise ValueError("n_representatives must be an integer.")
    if not 1 <= n_representatives <= n_sources:
        raise ValueError("n_representatives must be between one and the number of scenarios.")
    if isinstance(restarts, bool) or not isinstance(restarts, int) or restarts < 1:
        raise ValueError("restarts must be a positive integer.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")

    if target_weights is None:
        targets = np.full(n_representatives, 1.0 / n_representatives)
    else:
        targets = np.asarray(target_weights, dtype=float)
        if targets.shape != (n_representatives,):
            raise ValueError("target_weights must have one entry per representative.")
        if not np.isfinite(targets).all() or (targets <= 0).any():
            raise ValueError("target_weights must be finite and strictly positive.")
        if not np.isclose(targets.sum(), 1.0):
            raise ValueError("target_weights must sum to one.")

    values = scenarios.to_numpy(dtype=float)
    best_total = np.inf
    best_reps: np.ndarray | None = None
    for restart in range(restarts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2, restart]))
        initial = values[:, rng.choice(n_sources, size=n_representatives, replace=False)]
        total, reps = _alternate(values, source_weights, targets, initial, max_iter)
        if total < best_total:
            best_total, best_reps = total, reps

    LOG.info("Scenario reduction transport cost %.6g over %s paths.", best_total, n_sources)
    # Hours shared by all source paths (e.g. realized prices) must stay bit-identical,
    # because the stochastic model requires exact first-stage agreement.
    shared_hours = np.all(values == values[:, :1], axis=1)
    best_reps[shared_hours, :] = values[shared_hours, :1]
    columns = [f"scenario_{k:03d}" for k in range(n_representatives)]
    reduced = pd.DataFrame(best_reps, index=scenarios.index, columns=columns)
    weights = pd.DataFrame({"scenario": columns, "probability": targets})
    return reduced, weights


def apply_reduction(
    scenarios: pd.DataFrame,
    probabilities: pd.DataFrame,
    reduction: dict[str, Any] | None,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reduce scenarios when the reduction block is present and enabled.

    Returns the inputs unchanged when ``reduction`` is ``None`` or disabled.
    """
    if reduction is None:
        return scenarios, probabilities
    options = validate_reduction_config(reduction)
    if not options["enabled"]:
        return scenarios, probabilities
    return reduce_scenarios(
        scenarios,
        probabilities,
        options["n_representatives"],
        target_weights=options["target_weights"],
        seed=seed,
        restarts=options["restarts"],
        max_iter=options["max_iter"],
    )


def validate_reduction_config(reduction: dict[str, Any]) -> dict[str, Any]:
    """Return a reduction block with defaults applied and keys checked."""
    unknown = set(reduction) - REDUCTION_KEYS
    if unknown:
        raise ValueError(f"Unknown reduction keys: {sorted(unknown)}.")
    if "n_representatives" not in reduction:
        raise ValueError("reduction.n_representatives is required.")
    return {
        "enabled": bool(reduction.get("enabled", False)),
        "n_representatives": reduction["n_representatives"],
        "target_weights": reduction.get("target_weights"),
        "restarts": reduction.get("restarts", 3),
        "max_iter": reduction.get("max_iter", 100),
    }


def load_price_simulation_config(path: str | Path) -> dict[str, Any]:
    """Load the price-simulation JSON with ``generator`` and optional ``reduction`` blocks."""
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    return parse_price_simulation_config(config)


def parse_price_simulation_config(config: Any) -> dict[str, Any]:
    """Validate an in-memory price-simulation mapping and apply reduction defaults."""
    if not isinstance(config, dict):
        raise ValueError("Price simulation config must be a JSON object.")
    unknown = set(config) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown price simulation keys: {sorted(unknown)}.")
    if "generator" not in config:
        raise ValueError("Price simulation config requires a generator block.")
    generator = dict(config["generator"])
    unknown = set(generator) - GENERATOR_KEYS
    if unknown:
        raise ValueError(f"Unknown generator keys: {sorted(unknown)}.")
    reduction = config.get("reduction")
    if reduction is not None:
        reduction = validate_reduction_config(dict(reduction))
    return {"generator": generator, "reduction": reduction}


def _squared_distances(values: np.ndarray, reps: np.ndarray) -> np.ndarray:
    """Return squared Euclidean distances between each path and each representative."""
    path_norms = np.sum(values**2, axis=0)[:, None]
    rep_norms = np.sum(reps**2, axis=0)[None, :]
    return np.maximum(path_norms + rep_norms - 2.0 * (values.T @ reps), 0.0)


def _transport_plan(cost: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Solve the transport LP that splits source mass across representatives."""
    n_sources, n_reps = cost.shape
    row_sums = sparse.kron(sparse.identity(n_sources, format="csr"), np.ones((1, n_reps)), format="csr")
    col_sums = sparse.kron(np.ones((1, n_sources)), sparse.identity(n_reps, format="csr"), format="csr")
    result = linprog(
        cost.ravel(),
        A_eq=sparse.vstack([row_sums, col_sums], format="csr"),
        b_eq=np.concatenate([source, target]),
        bounds=(0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Transport LP failed: {result.message}")
    return result.x.reshape(n_sources, n_reps)


def _alternate(
    values: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    reps: np.ndarray,
    max_iter: int,
) -> tuple[float, np.ndarray]:
    """Alternate transport assignment and weighted-mean updates from ``reps``."""
    best_total = np.inf
    best_reps = reps
    for _ in range(max_iter):
        cost = _squared_distances(values, reps)
        plan = _transport_plan(cost, source, target)
        total = float(np.sum(plan * cost))
        if np.isfinite(best_total) and total >= best_total - 1e-10 * max(1.0, abs(best_total)):
            break
        best_total, best_reps = total, reps
        reps = values @ plan / target
    return best_total, best_reps
