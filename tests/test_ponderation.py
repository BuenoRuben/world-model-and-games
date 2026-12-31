"""Vérifier l'importance donnée à chaque pas d'une séquence."""

import pytest
import torch
from torch import nn

from tests.test_deroulement import creer_modele
from tests.test_entrainer_latent import sequence
from utils.custom.poids_pas import croissant, decroissant
from utils.losses import lire_losses
from utils.ponderation import calculer_poids, uniforme


def test_fonctions_fournies():
    """1. Compter à partir de 1, dans un sens ou dans l'autre."""
    assert list(croissant(5)) == [1, 2, 3, 4, 5]
    assert list(decroissant(5)) == [5, 4, 3, 2, 1]


# Prédictions 0,1, 0,2 et 0,3. Vraies images 0, 0,4 et 0,3 : les écarts au carré
# valent 0,01, 0,04 et 0.
ATTENDUS = [
    (uniforme, (0.01 + 0.04) / 3),
    (croissant, (1 * 0.01 + 2 * 0.04) / 6),
    (decroissant, (3 * 0.01 + 2 * 0.04) / 6),
]


def perte(ponderation, consistency="mse"):
    """Calculer les losses d'une dynamique qui ajoute 0,1 à chaque pas."""
    modele = creer_modele([[1., 0.]], [0.1])
    modele._pas_latents = -1
    modele._ponderation = ponderation
    modele._losses = lire_losses({"losses": {
        "prediction": {"fonction": "mse"},
        "reconstruction": {"fonction": "mse", "lambda": 0},
        "consistency": {"lambda": 1, "fonction": consistency},
    }})
    return modele._perte(sequence([0.], [0., 0.4, 0.3]), nn.MSELoss())[1]


@pytest.mark.parametrize("ponderation, attendu", ATTENDUS)
def test_moyenne_ponderee(ponderation, attendu):
    """2. Peser de la même façon la prédiction et la cohérence.

    Le latent recopie le pixel, donc les deux losses ont ici les mêmes écarts.
    """
    suivies = perte(ponderation)
    assert suivies["train_loss"].item() == pytest.approx(attendu)
    assert suivies["train_consistency"].item() == pytest.approx(attendu)


def test_seuls_les_rapports_comptent():
    """3. Multiplier tous les poids par 10 ne change rien."""
    grands = calculer_poids(lambda nombre: range(10, 10 * nombre + 1, 10), 5)
    torch.testing.assert_close(grands, calculer_poids(croissant, 5))
    assert grands.sum().item() == pytest.approx(1)


@pytest.mark.parametrize("poids, erreur", [
    ([1, 1], "3 poids attendus, 2 reçus"), ([1, -1, 1], "positifs"),
    ([0, 0, 0], "au moins un"), (4, "des nombres"),
], ids=["nombre", "negatif", "nuls", "pas_une_liste"])
def test_poids_refuses(poids, erreur):
    """4. Expliquer ce qui ne va pas dans les poids renvoyés."""
    with pytest.raises(ValueError, match=erreur):
        calculer_poids(lambda _: poids, 3)


def moyenne(predit, cible):
    """Faire la moyenne trop tôt, ce qui empêche de peser les pas."""
    return (predit - cible).square().mean()


def test_coherence_deja_moyennee():
    """5. Expliquer comment corriger une fonction qui renvoie un seul nombre."""
    with pytest.raises(ValueError, match="retirer .mean"):
        perte(uniforme, consistency="tests.test_ponderation.moyenne")
