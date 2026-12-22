"""Vérifier l'historique initial sans dépendre d'un moteur de jeu."""

import pytest
import torch

from environnements.base import EnvironnementBase


class EnvironnementDemo(EnvironnementBase):
    """Afficher un seul pixel blanc pour distinguer l'image d'un fond vide."""

    longueur_historique_recommandee = 2
    pixel_min, pixel_max = 0, 1

    def __init__(self, longueur_historique=2, forme=(1, 48, 64)):
        super().__init__(longueur_historique)
        self.canaux, self.hauteur, self.largeur = forme

    def reinitialiser(self, graine=42):
        return self._historique_initial()

    def rendre(self):
        image = torch.zeros(self.canaux, self.hauteur, self.largeur, dtype=torch.uint8)
        image[:, 0, 0] = 1
        return image

    def avancer(self, touches):
        raise AssertionError("Une initialisation ne doit pas avancer le jeu")

    def encoder_entrees(self, touches):
        raise NotImplementedError


def test_historique_configure_prioritaire():
    jeu = EnvironnementDemo(longueur_historique=4)
    assert jeu.longueur_historique_recommandee == 2
    assert jeu.reinitialiser().shape[0] == 4


@pytest.mark.parametrize("forme", [(1, 48, 64), (3, 32, 32)])
def test_forme_historique(forme):
    images = EnvironnementDemo(forme=forme).reinitialiser()
    assert images.shape == (2, *forme)
    assert images.dtype == torch.uint8


def test_historique_repete_image_initiale():
    jeu = EnvironnementDemo()
    assert all(torch.equal(image, jeu.rendre()) for image in jeu.reinitialiser())


def test_images_historique_independantes():
    images = EnvironnementDemo().reinitialiser()
    images[0, 0, 0, 0] = 0
    assert images[1, 0, 0, 0].item() == 1
