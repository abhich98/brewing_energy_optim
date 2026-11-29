"""Create unique run directories and record input provenance."""

import hashlib
import importlib.metadata
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_run(
    root: Path, data_dir: Path, config_path: Path, kind: str, inputs: list[Path]
) -> Path:
    """Create a run directory with Git, DVC, configuration and input hashes."""
    run = root / "results" / "price_forecasting" / (
        f"{kind}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    )
    run.mkdir(parents=True, exist_ok=False)

    # Capture repository and DVC state alongside hashes of the actual inputs.
    git_root = Path(
        subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"], text=True
        ).strip()
    )
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    )

    dvc_file = root / "data.dvc"
    dvc_status = json.loads(
        subprocess.check_output(
            ["dvc", "status", "--json", str(dvc_file)], cwd=root, text=True
        )
    )
    if dvc_status:
        logging.getLogger(__name__).warning(
            "The local data directory differs from the recorded DVC version: %s", dvc_status
        )

    sources = sorted((root / "forecasting").glob("*.py")) + [
        root / "run_price_training.py",
        root / "run_price_forecast.py",
        git_root / "pyproject.toml",
        git_root / "uv.lock",
    ]
    files = sorted(data_dir.glob("*.csv")) + [config_path, dvc_file] + sources + inputs

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        "git_root": str(git_root),
        "git_revision": revision,
        "git_tracked_status": status.splitlines(),
        "dvc_metadata": dvc_file.read_text(),
        "dvc_status": dvc_status,
        "command": sys.argv,
        "python": sys.version,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("skforecast", "xgboost-cpu", "pandas", "holidays", "scikit-learn", "joblib")
        },
        "files_sha256": {
            str(path.resolve()): sha256(path) for path in files
        },
    }

    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (run / "config.json").write_text(config_path.read_text())
    return run
