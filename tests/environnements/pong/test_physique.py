"""Vérifier les rebonds et les limites de contact au pixel près."""

import pytest

from environnements.pong.physique import Balle


@pytest.mark.parametrize("y, dy", [(6, -1), (46, 1)], ids=["haut", "bas"])
def test_mur(jeu, y, dy):
    """Rebondir sans arrêt entre le score et le bas de l'image."""
    jeu.balle = Balle(x=30, y=y, dx=1, dy=dy)
    jeu.avancer([])
    assert jeu.balle == Balle(x=31, y=y - dy, dx=1, dy=-dy)


@pytest.mark.parametrize("x, dx", [(4, -1), (58, 1)], ids=["gauche", "droite"])
def test_contact_central(jeu, x, dx):
    """Au centre de la raquette, seule la direction horizontale change."""
    # À gauche, la balle commence en colonne 4, juste après la raquette (2, 3).
    # À droite, elle occupe les colonnes 58 et 59, juste avant la raquette (60, 61).
    # La balle descend de 25 à 26 avant la collision. Ses lignes 26 et 27
    # coïncident alors avec les deux lignes centrales de la raquette (22 à 31).
    jeu.balle = Balle(x=x, y=25, dx=dx, dy=1)
    _, termine = jeu.avancer([])
    assert jeu.balle == Balle(x=x - dx, y=26, dx=-dx, dy=1)
    assert jeu.scores == [0, 0]
    assert not termine


def test_recouvrement_un_pixel(jeu):
    """La dernière ligne de la balle touche le haut de la raquette."""
    # Après le mouvement vertical, la balle occupe 21 et 22, la raquette 22 à 31.
    jeu.balle = Balle(x=4, y=20, dx=-1, dy=1)
    jeu.avancer([])
    assert jeu.balle == Balle(x=5, y=21, dx=1, dy=-1)
    assert jeu.scores == [0, 0]


def test_rate_un_pixel(jeu):
    """Une ligne plus haut, la balle manque la raquette gauche."""
    # La balle occupe 20 et 21 au contact. La raquette commence à 22.
    jeu.balle = Balle(x=4, y=19, dx=-1, dy=1)
    jeu.avancer([])
    assert jeu.scores == [0, 1]
