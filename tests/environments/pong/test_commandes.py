"""Comparer les touches enregistrées et leur effet sur les raquettes."""

import pytest
import torch


# Départ à la ligne 22 des deux côtés. Ordre des bits : Z, S, haut, bas.
@pytest.mark.parametrize("touches, positions, encode", [
    (["z", "down"], [21, 23], [1, 0, 0, 1]),
    (["a", "e", "space"], [22, 22], [0, 0, 0, 0]),
    (["z", "s"], [22, 22], [1, 1, 0, 0]),
], ids=["simultanees", "inconnue", "opposees"])
def test_commandes(jeu, touches, positions, encode):
    """Distinguer le mouvement résultant des touches effectivement pressées."""
    x_precedent = jeu.balle.x
    jeu.avancer(touches)
    assert jeu.raquettes == positions
    assert jeu.balle.x != x_precedent
    entrees = jeu.encoder_entrees(touches)
    assert entrees.dtype == torch.bool
    assert entrees.tolist() == encode


def test_limites_raquettes(jeu):
    """Rester sous le score et dans l'écran malgré les commandes sortantes."""
    # Haut du terrain à 6, dernière position possible à 48 - 10 = 38.
    jeu.raquettes = [6, 38]
    jeu.avancer(["z", "down"])
    assert jeu.raquettes == [6, 38]
