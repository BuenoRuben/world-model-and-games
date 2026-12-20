"""Configuration fixe indépendante des réglages de la partie manuelle."""

import tomllib
from pathlib import Path

from environments.pong.game import Pong


def make_game() -> Pong:
    """Créer un match de référence à trois points."""
    with Path(__file__).with_name("config.toml").open("rb") as file:
        return Pong(tomllib.load(file))
