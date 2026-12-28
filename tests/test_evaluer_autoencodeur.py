"""Contrôler les mesures de validation sur des valeurs calculables à la main."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from models.autoencoders import Auto_Encoder
from models.base import Modele


def partition(*batchs):
    """Fournir les pixels des batchs sans dépendre des archives de jeu."""
    dataset = Mock()
    dataset.batchs_historiques.return_value = [
        torch.tensor(valeurs, dtype=torch.float32).reshape(-1, 1, 1, 1, 1)
        for valeurs in batchs
    ]
    return dataset


class Projection(Modele, nn.Linear):
    """Évaluer une projection avec les comparaisons d'un autoencodeur."""

    _batchs = Auto_Encoder._batchs
    _comparaisons = Auto_Encoder._comparaisons


def sortie_constante(valeur):
    """Construire une projection dont seul le biais détermine la sortie."""
    modele = Projection(1, 1)
    nn.init.zeros_(modele.weight)
    nn.init.constant_(modele.bias, valeur)
    return modele


def test_trois_metriques():
    """Comparer deux erreurs de 0,25 et deux de 0,5 sur quatre pixels."""
    modele = sortie_constante(0)
    prediction = torch.tensor([0.25, 0.75, 0.5, 0.5])
    modele.forward = lambda x: prediction.reshape_as(x)
    bilan = modele.evaluer(partition([0, 1, 1, 0]), 4)
    # BCE = -(log(0,75) + log(0,5)) / 2.
    assert bilan["modele"] == pytest.approx(
        {"mae": 0.375, "mse": 0.15625, "bce": 0.49041463}
    )


def test_references_binaires():
    """Deux pixels blancs prédits noirs contribuent chacun pour 100 à la BCE."""
    bilan = sortie_constante(0.5).evaluer(partition([0, 1, 1, 0]), 4, references=True)
    assert bilan["noir"] == {"bce": 50, "mae": 0.5, "mse": 0.5}
    assert bilan["copie"] == {"bce": 0, "mae": 0, "mse": 0}


def test_moyenne_ponderee():
    """Un seul pixel erroné sur trois, dans le dernier batch de taille un."""
    bilan = sortie_constante(0).evaluer(partition([0, 0], [1]), 2)
    assert bilan["modele"]["mae"] == pytest.approx(1 / 3)


def test_bce_hors_domaine():
    """Conserver -0,5 et 1,5 pour les autres mesures même si la BCE est impossible."""
    modele = sortie_constante(-0.5)
    nn.init.constant_(modele.weight, 2)
    bilan = modele.evaluer(partition([0, 1]), 2)
    assert bilan["modele"] == {"bce": None, "mae": 0.5, "mse": 0.25}


@pytest.mark.parametrize("initial", [True, False])
def test_mode_restaure(initial):
    """Passer en évaluation pendant le calcul puis restaurer le mode précédent."""
    modele = sortie_constante(0).train(initial)
    modes = []
    modele.register_forward_hook(lambda m, x, y: modes.append(m.training))
    modele.evaluer(partition([0]), 1)
    assert modes == [False]
    assert modele.training is initial


def test_sans_gradients():
    """Observer l'état des gradients à l'intérieur du passage avant."""
    modele = sortie_constante(0)
    gradients = []
    modele.register_forward_hook(lambda *_: gradients.append(torch.is_grad_enabled()))
    with torch.enable_grad():
        modele.evaluer(partition([0]), 1)
    assert gradients == [False]
