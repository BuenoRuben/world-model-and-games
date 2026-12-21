"""Vérifier le déroulement d'un match et son redémarrage."""

from dataclasses import replace

import pytest
import torch

from environments.pong.physics import Ball
from .factory import make_game


def test_seeded_match(game):
    """Comparer aussi les images après le service, quand la direction est visible."""
    other = make_game()
    assert torch.equal(game.reset(42), other.reset(42))
    for keys in ([], ["z"], ["z", "up"], ["s"], []):
        frame, done = game.step(keys)
        other_frame, other_done = other.step(keys)
        assert torch.equal(frame, other_frame)
        assert done == other_done


@pytest.mark.parametrize("x, dx, score, column", [
    (58, 1, [1, 0], 1),
    (4, -1, [0, 1], 62),
], ids=["left_scores", "right_scores"])
def test_point_and_serve(game, x, dx, score, column):
    """Afficher le point immédiatement et servir vers le joueur qui marque."""
    game.ball = Ball(x=x, y=10, dx=dx, dy=1)
    frame, done = game.step([])
    assert game.scores == score
    assert not done
    # Une barre verticale de quatre pixels blancs, lignes 1 à 4 incluses.
    first_score_bar = frame[0, 1:5, column]
    assert first_score_bar.sum().item() == 4
    # Centre du terrain, sans les six lignes du score, pour une balle 2 x 2.
    assert (game.ball.x, game.ball.y) == (31, 26)
    assert game.ball.dx == -dx


def test_match_point(game):
    """Conserver le score final et empêcher un pas de plus après le match."""
    game.scores = [2, 1]
    game.ball = Ball(x=58, y=10, dx=1, dy=1)
    frame, done = game.step([])
    assert done
    assert game.scores == [3, 1]
    assert (game.ball.x, game.ball.y) != (31, 26)
    # Trois barres à gauche et une à droite dans les six lignes du score.
    expected_score = torch.zeros((1, 6, 64), dtype=torch.uint8)
    expected_score[0, 1:5, [1, 3, 5, 62]] = 1
    score_band = frame[:, :6, :]
    assert torch.equal(score_band, expected_score)
    with pytest.raises(RuntimeError, match="reset"):
        game.step([])


def test_reset_after_match(game):
    """Effacer le score et recentrer les objets avant de pouvoir rejouer."""
    game.scores = [2, 1]
    game.ball = Ball(x=58, y=10, dx=1, dy=1)
    _, done = game.step(["s", "up"])
    assert done
    history = game.reset(seed=42)
    assert game.scores == [0, 0]
    assert game.paddles == [22, 22]
    assert (game.ball.x, game.ball.y) == (31, 26)
    assert not game.done
    assert history.shape == (2, 1, 48, 64)
    assert all(torch.equal(image, game.render()) for image in history)
    assert not game.step([])[1]


def test_match_step_limit(game):
    """Arrêter le match avant le premier point et réarmer la limite au redémarrage."""
    game.rules = replace(game.rules, max_episode_steps=5)
    for _ in range(4):
        assert not game.step([])[1]
    frame, done = game.step([])
    assert done
    assert game.scores == [0, 0]
    assert torch.equal(frame, game.render())
    with pytest.raises(RuntimeError, match="reset"):
        game.step([])
    game.reset()
    assert not game.step([])[1]
