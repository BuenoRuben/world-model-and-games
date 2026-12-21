"""Exécuter les mêmes vérifications de collecte pour chaque environnement."""

import tomllib
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from utils.collection import collect_episodes
from utils.config import available_games
from utils.recording import load

GAMES = available_games()


@pytest.fixture(params=GAMES)
def collect_game(request, tmp_path):
    """Utiliser les paramètres de référence du jeu et isoler les sorties."""
    name = request.param
    path = Path(__file__).parent / name / "config.toml"
    with path.open("rb") as file:
        config = tomllib.load(file)
    config["experiment"].update(game=name, seed=42, data_dir=str(tmp_path))
    controller = import_module(f"environments.{name}.controller")

    def run(folder, count=1, save_frames=True):
        """Charger les épisodes produits dans un dossier réservé au lancement."""
        config["collection"] = {"episodes": count}
        config["recording"] = {"save_frames": save_frames}
        directory = tmp_path / folder
        rows = list(collect_episodes(config, directory, controller.Parameters()))
        assert len(rows) == count
        return [load(directory / row["file"]) for row in rows]

    return run


if GAMES:
    def test_reproducible_collection(collect_game):
        """Reproduire les graines, commandes et pixels des trois épisodes."""
        first = collect_game("first", count=3)
        second = collect_game("second", count=3)
        for original, copy in zip(first, second, strict=True):
            assert original.seed == copy.seed
            assert original.actions == copy.actions
            np.testing.assert_array_equal(original.frames, copy.frames, strict=True)

    def test_collection_without_frames(collect_game):
        """Retrouver toutes les images du même épisode depuis ses commandes."""
        original, = collect_game("full")
        compact, = collect_game("compact", save_frames=False)
        assert compact.frames is None
        assert original.actions == compact.actions
        np.testing.assert_array_equal(compact.render(), original.frames, strict=True)

    def test_headless_collection(collect_game):
        """Collecter un épisode sans autoriser la création de fenêtre Pygame."""
        with patch("pygame.display.set_mode", side_effect=AssertionError) as window:
            collect_game("headless")
            window.assert_not_called()
