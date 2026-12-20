"""Vérifier les rebonds et les limites de contact au pixel près."""

import pytest

from environments.pong.physics import Ball


@pytest.mark.parametrize("y, dy", [(6, -1), (46, 1)], ids=["top", "bottom"])
def test_wall(game, y, dy):
    """Rebondir sans arrêt entre le score et le bas de l'image."""
    game.ball = Ball(x=30, y=y, dx=1, dy=dy)
    game.step([])
    assert game.ball == Ball(x=31, y=y - dy, dx=1, dy=-dy)


@pytest.mark.parametrize("x, dx", [(4, -1), (58, 1)], ids=["left", "right"])
def test_center_hit(game, x, dx):
    """Au centre de la raquette, seule la direction horizontale change."""
    # À gauche, la balle commence en colonne 4, juste après la raquette (2, 3).
    # À droite, elle occupe les colonnes 58 et 59, juste avant la raquette (60, 61).
    # La balle descend de 25 à 26 avant la collision. Ses lignes 26 et 27
    # coïncident alors avec les deux lignes centrales de la raquette (22 à 31).
    game.ball = Ball(x=x, y=25, dx=dx, dy=1)
    _, done = game.step([])
    assert game.ball == Ball(x=x - dx, y=26, dx=-dx, dy=1)
    assert game.scores == [0, 0]
    assert not done


def test_one_pixel_overlap(game):
    """La dernière ligne de la balle touche le haut de la raquette."""
    # Après le mouvement vertical, la balle occupe 21 et 22, la raquette 22 à 31.
    game.ball = Ball(x=4, y=20, dx=-1, dy=1)
    game.step([])
    assert game.ball == Ball(x=5, y=21, dx=1, dy=-1)
    assert game.scores == [0, 0]


def test_miss_by_one_pixel(game):
    """Une ligne plus haut, la balle manque la raquette gauche."""
    # La balle occupe 20 et 21 au contact. La raquette commence à 22.
    game.ball = Ball(x=4, y=19, dx=-1, dy=1)
    game.step([])
    assert game.scores == [0, 1]
