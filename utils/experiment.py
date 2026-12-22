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


def named_directory(root: Path, name: str = "_default",
                    paired_root: Path | None = None) -> Path:
    """Réserver un nom libre, éventuellement dans les deux dossiers associés."""
    if name == "_default":
        name = datetime.now().strftime("%Y%m%d_%H%M")
    if not name or Path(name).name != name or name in (".", "..") or ":" in name:
        raise ValueError("Le nom doit être un nom de dossier simple")
    root.mkdir(parents=True, exist_ok=True)
    if paired_root is not None:
        paired_root.mkdir(parents=True, exist_ok=True)
    number = 0
    while True:
        candidate = name if number == 0 else f"{name}-{number}"
        directory = root / candidate
        try:
            directory.mkdir()
        except FileExistsError:
            number += 1
            continue
        if paired_root is not None:
            try:
                (paired_root / candidate).mkdir()
            except FileExistsError:
                directory.rmdir()
                number += 1
                continue
        return directory


def start_experiment(path: str | Path = DEFAULT_CONFIG, *,
                     name: str | None = None,
                     paired_root: Path | None = None) -> tuple[dict, Path]:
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
    if name is None:
        directory = Path(mkdtemp(prefix=now.strftime("%Y%m%d_%H%M%SZ_"), dir=root))
    else:
        directory = named_directory(root, name, paired_root)
    (directory / "pipeline.toml").write_bytes(content)
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return config, directory
