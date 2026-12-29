"""Vérifier quelle époque est gardée quand les scores et les BCE sont imposés."""

import pytest
import torch
from torch import nn

from models.base import Modele


class Impose(Modele):
    """Compter les époques dans un poids et suivre une BCE choisie par le test."""

    def __init__(self, bces):
        """Recevoir la BCE de validation des époques 1, 2, etc."""
        super().__init__()
        self.bces = bces
        self.epoque = nn.Parameter(torch.zeros(1))

    def _entrainer_epoque(self, *_):
        """Remplacer l'apprentissage par un compteur visible dans les poids."""
        with torch.no_grad():
            self.epoque += 1
        return {"train_loss": 0.0}

    def evaluer(self, dataset, batch_size, *, references=False):
        """Donner la BCE de l'époque courante. Le bilan initial n'est pas candidat."""
        epoque = int(self.epoque.item())
        return {"modele": {"bce": self.bces[epoque - 1] if epoque else 1.0}}


def epoque_gardee(bces, scores=None):
    """Entraîner deux époques et lire les poids restaurés à la fin."""
    modele = Impose(bces)

    def noter(modele, _):
        """Donner le score de l'époque courante."""
        epoque = int(modele.epoque.item())
        return scores[epoque - 1] if epoque else 0.0

    metrique = None if scores is None else noter
    reglages = dict(optimizer="sgd", learning_rate=1, batch_size=1, epochs=2,
                    patience=2)
    communs = dict(loss="binary_cross_entropy", graine=42)
    bilans = list(modele.entrainer(None, None, reglages, communs, metrique=metrique))
    assert bilans[-1]["meilleure_epoque"] == modele.epoque.item()
    return modele.epoque.item()


@pytest.mark.parametrize("scores, attendue", [(None, 1), ([0.2, 0.9], 2)],
                         ids=["loss", "metrique"])
def test_la_metrique_choisit_l_epoque(scores, attendue):
    """1. La BCE préfère l'époque 1, la simulation l'époque 2."""
    assert epoque_gardee([0.1, 0.3], scores) == attendue


@pytest.mark.parametrize("bces, attendue", [([0.3, 0.1], 2), ([0.1, 0.3], 1)])
def test_la_loss_departage(bces, attendue):
    """2. À score égal, garder la plus petite BCE."""
    assert epoque_gardee(bces, [0.5, 0.5]) == attendue
