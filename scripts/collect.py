"""Lancer une collecte pour le jeu sélectionné dans pipeline.toml."""

import json
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

from utils.collection import collect_episodes
from utils.config import DEFAULT_CONFIG
from utils.experiment import start_experiment


def collect(path: Path = DEFAULT_CONFIG) -> Path:
    """Archiver les paramètres et relier le manifeste aux résultats du lancement."""
    config, run = start_experiment(path)
    experiment = config["experiment"]
    name = experiment["game"]
    module = import_module(f"environments.{name}.controller")
    parameters = module.Parameters()
    directory = path.resolve().parent / experiment["data_dir"] / name / "collections"
    directory = directory / run.name
    directory.mkdir(parents=True)
    (run / "collection.json").write_text(
        json.dumps(asdict(parameters), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    episodes = list(collect_episodes(config, directory, parameters))
    manifest = {"run": run.name, "game": name, "episodes": episodes}
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return directory


if __name__ == "__main__":
    print(f"Épisodes enregistrés dans {collect()}")
