"""Conserver les paramètres de chaque expérience."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

from .config import DEFAULT_CONFIG, parse_config


def _git_commit() -> str | None:
    """Lire le commit courant du projet sans le modifier, ou renvoyer None."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=DEFAULT_CONFIG.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def start_experiment(path: str | Path = DEFAULT_CONFIG) -> tuple[dict, Path]:
    """Archiver la configuration et renvoyer les paramètres et le dossier créés."""
    path = Path(path).resolve()
    content = path.read_bytes()
    config = parse_config(content)
    experiment = config["experiment"]
    now = datetime.now(timezone.utc)
    metadata = {
        "started_at": now.isoformat(),
        "seed": experiment["seed"],
        "git_commit": _git_commit(),
    }

    root = path.parent / experiment["results_dir"]
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=now.strftime("%Y%m%d_%H%M%SZ_"), dir=root))
    (directory / "pipeline.toml").write_bytes(content)
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return config, directory
