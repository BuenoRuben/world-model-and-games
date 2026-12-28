"""Configuration fixe indépendante de pipeline.toml."""

import tomllib
from pathlib import Path

from environments.carre.jeu import Carre, Regles


def fabriquer_jeu() -> Carre:
    """Créer un carré de référence."""
    with Path(__file__).with_name("config.toml").open("rb") as fichier:
        return Carre(Regles(**tomllib.load(fichier)["jeux"]["carre"]))
