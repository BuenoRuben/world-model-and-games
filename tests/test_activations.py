"""Vérifier la lecture des activations de PyTorch écrites dans le TOML."""

import pytest
import torch
from torch import nn

from models.activations import creer_activation


@pytest.mark.parametrize("description, entrees, attendu", [
    # Au-delà du seuil, Softshrink rapproche les valeurs de 0 de 0,5.
    ("softshrink:0.5", [-2, 0.3, 2], [-1.5, 0, 1.5]),
    # Des bornes différentes détectent deux paramètres inversés.
    ("hardtanh:-2:3", [-5, 1, 5], [-2, 1, 3]),
    ("leaky_relu:negative_slope=0.5", [-2, 4], [-1, 4]),
], ids=["un_parametre", "deux_dans_l_ordre", "nomme"])
def test_parametres(description, entrees, attendu):
    """1. Chaque paramètre agit sur les valeurs comme dans PyTorch."""
    sortie = creer_activation(description, "couche")(torch.tensor(entrees).float())
    torch.testing.assert_close(sortie, torch.tensor(attendu).float())


@pytest.mark.parametrize("nom", ["leaky_relu", "LeakyReLU"])
def test_ecriture_du_nom(nom):
    """2. Les majuscules et les tirets bas ne changent pas la classe."""
    assert type(creer_activation(nom, "couche")) is nn.LeakyReLU


@pytest.mark.parametrize("description", [
    "softshrink:abc", "softshrink:-1", "sigmoid:3", "glu",
], ids=["texte", "negatif", "en_trop", "dimensions"])
def test_activation_refusee(description):
    """3. Citer la couche et la description fautives dès la création."""
    with pytest.raises(ValueError, match=f"couche 2 : '{description}' refusée"):
        creer_activation(description, "couche 2")


def test_seuillage_par_bloc():
    """4. Raccourcir le vecteur entier, sans changer sa direction."""
    vecteurs = torch.tensor([[3., 4.], [0.6, 0.6]])
    sortie = creer_activation("block_softshrink:1", "couche")(vecteurs)
    # (3, 4) a une longueur de 5, ramenée à 4. (0,6, 0,6) est plus court que le seuil.
    torch.testing.assert_close(sortie, torch.tensor([[2.4, 3.2], [0., 0.]]))
