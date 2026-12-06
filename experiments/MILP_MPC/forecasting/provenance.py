"""Gate forecasting runs and record their Git and DVC versions."""

import json
import logging
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import yaml

LOG = logging.getLogger(__name__)


def _git_output(repository: Path, *arguments: str) -> str:
    """Run a Git query from the repository root and return its output."""
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments], text=True
    ).strip()


def create_run(
    root: Path,
    config_path: Path,
    current_script: Path,
    kind: str,
    skip_gates: bool = False,
    extra: dict | None = None,
) -> Path:
    """Check committed inputs, then create a run directory and minimal manifest.

    The DVC gate requires a tracked, committed DVC file and a clean `dvc status`.
    The source gate requires the forecasting module and both runner scripts to
    be committed with no staged, unstaged, or untracked changes. Both gates run
    before output directories are created unless `skip_gates` is true.
    """
    repository = Path(
        _git_output(root, "rev-parse", "--show-toplevel")
    )
    dvc_file = root / "data.dvc"
    forecasting_dir = root / "forecasting"

    dvc_relative = dvc_file.resolve().relative_to(repository).as_posix()
    module_relative = (forecasting_dir).resolve().relative_to(repository).as_posix()
    runner_path = Path(current_script).resolve().relative_to(repository).as_posix()

    source_paths = [module_relative, runner_path]

    if not skip_gates:
        # Gate 1: the DVC pointer is committed and matches the local dataset.
        tracked_dvc = _git_output(repository, "ls-files", "--", dvc_relative)
        if not tracked_dvc:
            raise RuntimeError(f"DVC tracking file is not git tracked: {dvc_relative}")

        dvc_changes = _git_output(
            repository,
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            dvc_relative,
        )
        if dvc_changes:
            raise RuntimeError(
                f"DVC tracking file has uncommitted changes: {dvc_relative}\n"
                f"{dvc_changes}"
            )

        dvc_result = subprocess.run(
            ["dvc", "status", "--json", dvc_relative],
            cwd=repository,
            capture_output=True,
            text=True,
        )
        if dvc_result.returncode:
            raise RuntimeError(f"DVC status check failed: {dvc_result.stderr.strip()}")
        dvc_status = json.loads(dvc_result.stdout)
        if dvc_status:
            raise RuntimeError(
                "DVC data is not up to date with its committed tracking file:\n"
                + json.dumps(dvc_status, indent=2)
            )

        # Gate 2: the module and current entry-point script are committed and clean.
        untracked_sources = [
            path
            for path in source_paths
            if not _git_output(repository, "ls-files", "--", path)
        ]
        if untracked_sources:
            raise RuntimeError(
                "Source is not git tracked: " + ", ".join(untracked_sources)
            )

        uncommitted_changes = _git_output(
            repository,
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            *source_paths,
        )
        if uncommitted_changes:
            raise RuntimeError(
                "Forecasting source has uncommitted changes:\n"
                f"{uncommitted_changes}"
            )

    git_commit = _git_output(repository, "rev-parse", "HEAD")
    dvc_commit = _git_output(
        repository, "log", "-1", "--format=%H", "--", dvc_relative
    ) or None
    dvc_metadata = yaml.safe_load(dvc_file.read_text()) if dvc_file.exists() else {}
    dvc_outputs = [
        {"path": output["path"], "md5": output["md5"]}
        for output in (dvc_metadata or {}).get("outs", [])
        if "path" in output and "md5" in output
    ]
    if not skip_gates and (not dvc_commit or not dvc_outputs):
        raise RuntimeError(f"Could not read the committed DVC version from {dvc_relative}")
    if skip_gates:
        LOG.warning(
            "Skipping DVC and source gates. Git commit: %s; DVC tracking commit: %s; "
            "DVC outputs: %s",
            git_commit,
            dvc_commit or "unavailable",
            dvc_outputs or "unavailable",
        )

    # Record the repository commit and the available DVC data version.
    run = root / "results" / "price_forecasting" / (
        f"{kind}-{uuid4().hex[:12]}"
    )
    run.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, run / "config.json")
    manifest = {
        "git_commit": git_commit,
        "dvc": {
            "tracking_file_commit": dvc_commit,
            "outputs": dvc_outputs,
        },
        "run": extra or {},
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    return run
