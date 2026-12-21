"""Lancer le jeu sélectionné dans pipeline.toml."""

import argparse
from importlib import import_module

from utils.config import load_config


def main() -> None:
    """Transmettre la configuration au module de jeu manuel choisi."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Enregistrer le match")
    args = parser.parse_args()
    config = load_config()
    game = config["experiment"]["game"]
    play = import_module(f"environments.{game}.play").play
    if args.record:
        play(config, record=True)
    else:
        play(config)


if __name__ == "__main__":
    main()
