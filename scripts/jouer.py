"""Lancer le jeu sélectionné dans pipeline.toml."""

import argparse
from importlib import import_module

from utils.config import charger_config


def main() -> None:
    """Transmettre la configuration au module de jeu manuel choisi."""
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument(
        "--enregistrer", action="store_true", help="Enregistrer le match"
    )
    arguments = analyseur.parse_args()
    config = charger_config()
    jeu = config["experience"]["jeu"]
    jouer = import_module(f"environnements.{jeu}.jouer").jouer
    if arguments.enregistrer:
        jouer(config, enregistrer=True)
    else:
        jouer(config)


if __name__ == "__main__":
    main()
