"""Configuration fixe indépendante des réglages de la partie manuelle."""

import tomllib
from pathlib import Path

from environnements.pong.jeu import Pong


def fabriquer_jeu() -> Pong:
    """Créer un match de référence à trois points."""
    with Path(__file__).with_name("config.toml").open("rb") as fichier:
        return Pong(tomllib.load(fichier))
