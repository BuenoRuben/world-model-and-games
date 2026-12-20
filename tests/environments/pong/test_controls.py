"""Comparer les touches enregistrées et leur effet sur les raquettes."""

import pytest
import torch


# Départ à la ligne 22 des deux côtés. Ordre des bits : Z, S, haut, bas.
@pytest.mark.parametrize("keys, positions, encoded", [
    (["z", "down"], [21, 23], [1, 0, 0, 1]),
    (["a", "e", "space"], [22, 22], [0, 0, 0, 0]),
    (["z", "s"], [22, 22], [1, 1, 0, 0]),
], ids=["simultaneous", "unknown", "opposite"])
def test_controls(game, keys, positions, encoded):
    """Distinguer le mouvement résultant des touches effectivement pressées."""
    previous_x = game.ball.x
    game.step(keys)
    assert game.paddles == positions
    assert game.ball.x != previous_x
    inputs = game.encode_inputs(keys)
    assert inputs.dtype == torch.bool
    assert inputs.tolist() == encoded


def test_paddle_bounds(game):
    """Rester sous le score et dans l'écran malgré les commandes sortantes."""
    # Haut du terrain à 6, dernière position possible à 48 - 10 = 38.
    game.paddles = [6, 38]
    game.step(["z", "down"])
    assert game.paddles == [6, 38]
