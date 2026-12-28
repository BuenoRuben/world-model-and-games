"""Vérifier le balancement du pendule et sa remise à zéro."""

from math import radians

import pytest
import torch

from environments.pendule.jeu import Regles
from .fabrique import fabriquer_jeu


@pytest.fixture
def jeu():
    """Isoler l'état de chaque scénario."""
    return fabriquer_jeu()


def test_aller_retour(jeu):
    """1. Atteindre la droite en 20 pas et revenir au départ en 40, sans freiner."""
    depart = jeu.rendre()
    for _ in range(3):
        assert jeu.angle == pytest.approx(radians(-45))
        for _ in range(20):
            jeu.avancer([])
        assert jeu.angle == pytest.approx(radians(45))
        # L'extrémité droite est l'image du départ dans un miroir.
        assert torch.equal(jeu.rendre(), depart.flip(-1))
        for _ in range(20):
            image, _ = jeu.avancer([])
        assert torch.equal(image, depart)


def test_images_successives_differentes(jeu):
    """2. Rendre le sens du mouvement visible à chaque pas."""
    images = [jeu.rendre()] + [jeu.avancer([])[0] for _ in range(40)]
    for avant, apres in zip(images, images[1:]):
        assert not torch.equal(avant, apres)
    paires = {(avant.numpy().tobytes(), apres.numpy().tobytes())
              for avant, apres in zip(images, images[1:])}
    assert len(paires) == 40


def test_espace(jeu):
    """3. Revenir au départ depuis chaque position et y rester en maintenant."""
    depart = jeu.rendre()
    jeu.avancer([])
    suivante = jeu.rendre()
    for position in range(40):
        jeu.reinitialiser()
        for _ in range(position):
            jeu.avancer([])
        for _ in range(3):
            assert torch.equal(jeu.avancer(["space"])[0], depart)
        assert torch.equal(jeu.avancer([])[0], suivante)


@pytest.mark.parametrize("reglage", [
    {"longueur_tige": 45, "amplitude_degres": 20}, {"largeur": 50},
    {"amplitude_degres": 90}, {"periode": 0},
], ids=["trop_long", "trop_large", "angle_droit", "periode_nulle"])
def test_reglages_impossibles(jeu, reglage):
    """4. Refuser un pendule qui sort de l'image ou ne peut pas balancer."""
    with pytest.raises(ValueError):
        Regles(**vars(jeu.regles) | reglage)
