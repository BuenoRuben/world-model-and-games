"""Contrôler le fichier et la visionneuse sans simulateur installé pour ce jeu."""

from unittest.mock import patch

import numpy as np
import pygame
import pytest

from scripts.relire import relire
from utils.enregistrement import Enregistrement, charger


@pytest.fixture
def match():
    """Trois images distinctes et deux commandes, dont une sans touche."""
    images = np.array([[[[0, 0]]], [[[0, 1]]], [[[1, 0]]]], dtype=np.uint8)
    return Enregistrement("demo", {}, 17, [["z", "x"], []], images)


def test_aller_retour(tmp_path, match):
    """Retrouver les pixels, le type et toutes les touches après compression."""
    restaure = charger(match.sauvegarder(tmp_path))
    np.testing.assert_array_equal(restaure.images, match.images, strict=True)
    assert restaure.commandes == [["z", "x"], []]
    assert restaure.graine == 17


def test_image_manquante(match):
    """Refuser deux images pour deux commandes dès la création."""
    with pytest.raises(ValueError, match="T [+] 1"):
        Enregistrement("demo", {}, 17, match.commandes, match.images[:2])


def test_alignement_relecture(tmp_path, match, monkeypatch):
    """Avancer d'un pas et contrôler les paires et les touches affichées."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    droite = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)
    fermeture = pygame.event.Event(pygame.QUIT)
    with (
        patch.object(pygame.event, "get", side_effect=[[droite], [fermeture]]),
        patch.object(pygame.display, "set_caption") as titre_fenetre,
        patch("scripts.relire.rendre") as dessiner,
    ):
        relire(match.sauvegarder(tmp_path))
    # Les deux images de largeur 2 sont séparées par une colonne blanche.
    premier, deuxieme = dessiner.call_args_list
    np.testing.assert_array_equal(premier.args[1], [[[0, 0, 1, 0, 1]]])
    np.testing.assert_array_equal(deuxieme.args[1], [[[0, 1, 1, 1, 0]]])
    assert "z + x" in titre_fenetre.call_args_list[0].args[0]
    assert "aucune touche" in titre_fenetre.call_args_list[1].args[0]
