"""Configuration fixe indépendante de pipeline.toml."""

import tomllib
from pathlib import Path

from environments.pendule.jeu import Pendule, Regles


def fabriquer_jeu() -> Pendule:
    """Créer un pendule de référence."""
    with Path(__file__).with_name("config.toml").open("rb") as fichier:
        return Pendule(Regles(**tomllib.load(fichier)["jeux"]["pendule"]))
