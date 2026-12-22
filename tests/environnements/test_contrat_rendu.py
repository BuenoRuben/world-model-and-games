"""Chaque jeu fournit une fonction make_game dans son module de test factory."""

from importlib import import_module

import pytest
import torch

from utils.config import jeux_disponibles

JEUX = jeux_disponibles()


def _verifier_image(jeu, image):
    """Vérifier le format annoncé sans exiger la présence des deux extrêmes."""
    assert isinstance(image, torch.Tensor)
    assert image.shape == (jeu.canaux, jeu.hauteur, jeu.largeur)
    assert image.dtype == torch.uint8
    assert jeu.pixel_min <= image.min().item()
    assert image.max().item() <= jeu.pixel_max


# Une paramétrisation vide créerait un cas ignoré au lieu de zéro cas.
if JEUX:
    @pytest.fixture(params=JEUX)
    def environnement(request):
        """Initialiser un jeu indépendant pour chaque vérification."""
        fabrique = import_module(f"tests.environnements.{request.param}.fabrique")
        jeu = fabrique.fabriquer_jeu()
        jeu.reinitialiser(graine=42)
        return jeu

    def test_contrat_rendu(environnement):
        """Contrôler le rendu au démarrage."""
        _verifier_image(environnement, environnement.rendre())

    def test_contrat_image_pas(environnement):
        """Contrôler l'image renvoyée directement après un pas sans touche."""
        image_suivante, _ = environnement.avancer([])
        _verifier_image(environnement, image_suivante)
