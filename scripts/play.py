"""Lancer le jeu sélectionné dans pipeline.toml."""

from importlib import import_module

from utils.config import load_config


def main() -> None:
    """Transmettre la configuration au module de jeu manuel choisi."""
    config = load_config()
    game = config["experiment"]["game"]
    import_module(f"environments.{game}.play").play(config)


if __name__ == "__main__":
    main()
