"""Chargement des paramètres communs aux expériences."""

import math
import tomllib
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "pipeline.toml"
ENVIRONMENTS = DEFAULT_CONFIG.parent / "environments"


def available_games() -> list[str]:
    """Lister les jeux dans un ordre stable, sans charger le TOML."""
    return sorted(
        folder.name for folder in ENVIRONMENTS.iterdir()
        if folder.is_dir() and not folder.name.startswith((".", "_"))
    )


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Lire le TOML et vérifier les paramètres communs avant une expérience."""
    return parse_config(Path(path).read_bytes())


def parse_config(content: bytes) -> dict:
    """Valider les mêmes octets que ceux archivés pour une expérience."""
    config = tomllib.loads(content.decode("utf-8"))

    game = config["experiment"]["game"]
    if not isinstance(game, str) or game not in available_games():
        raise ValueError(f"Jeu inconnu : {game}")

    if "collection" in config:
        episodes = config["collection"].get("episodes")
        if type(episodes) is not int or episodes < 1:
            raise ValueError("collection.episodes doit être un entier positif")

    history = config["dynamics"]["history_length"]
    if type(history) is not int or history < 1:
        raise ValueError("history_length doit être un entier positif")

    split_seed = config["dataset"].get("split_seed", config["experiment"]["seed"])
    if type(split_seed) is not int:
        raise ValueError("dataset.split_seed doit être un entier")

    fractions = [
        config["dataset"][f"{split}_fraction"]
        for split in ("train", "validation", "test")
    ]
    if not all(type(x) in (int, float) and 0 <= x <= 1 for x in fractions):
        raise ValueError("Chaque proportion doit être comprise entre 0 et 1")
    if not math.isclose(sum(fractions), 1):
        raise ValueError("La somme des proportions doit être égale à 1")

    return config
