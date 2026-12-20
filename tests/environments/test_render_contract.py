"""Chaque jeu fournit une fonction make_game dans son module de test factory."""

from importlib import import_module

import pytest
import torch

from utils.config import available_games

GAMES = available_games()


def _check_frame(game, frame):
    """Vérifier le format annoncé sans exiger la présence des deux extrêmes."""
    assert isinstance(frame, torch.Tensor)
    assert frame.shape == (game.channels, game.height, game.width)
    assert frame.dtype == torch.uint8
    assert game.pixel_min <= frame.min().item()
    assert frame.max().item() <= game.pixel_max


# Une paramétrisation vide créerait un cas ignoré au lieu de zéro cas.
if GAMES:
    @pytest.fixture(params=GAMES)
    def environment(request):
        """Initialiser un jeu indépendant pour chaque vérification."""
        factory = import_module(f"tests.environments.{request.param}.factory")
        game = factory.make_game()
        game.reset(seed=42)
        return game

    def test_render_contract(environment):
        """Contrôler le rendu au démarrage."""
        _check_frame(environment, environment.render())

    def test_step_frame_contract(environment):
        """Contrôler l'image renvoyée directement après un pas sans touche."""
        next_frame, _ = environment.step([])
        _check_frame(environment, next_frame)
