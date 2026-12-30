"""Vérifier l'optimiseur et le scheduler sur un seul poids, puis dans l'entraînement."""

import pytest
import torch

from models.base import Modele
from models.world_model import WorldModel
from tests.test_entrainer_dynamique import Transitions, configuration, creer_modele
from utils.optimisation import creer_optimiseur

COSINUS = "torch.optim.lr_scheduler.CosineAnnealingLR"


@pytest.fixture
def donnees():
    """Un historique noir et un blanc, dans un seul batch."""
    return Transitions([[0., 0.], [1., 1.]], [0., 1.], [0., 1.])


def entrainer(donnees, epochs, gel=0, **reglages):
    """Entraîner l'AE et la dynamique ensemble, avec Adam par défaut."""
    modele = creer_modele("sigmoid")
    config = configuration(epochs, gel)
    config["dynamique"] = {**config["dynamique"], **reglages}
    modele.autoencodeur.fige = True
    bilans = [bilan for _, bilan in modele.entrainer(donnees, donnees, config)]
    return modele, bilans


def test_valeurs_par_defaut(donnees):
    """1. Sans réglage, Adam garde les valeurs de PyTorch et un taux constant."""
    sans, bilans = entrainer(donnees, 3)
    avec, _ = entrainer(
        donnees, 3, optimizer_params=dict(betas=[0.9, 0.999], weight_decay=0),
        lr_scheduler="aucun", lr_scheduler_params={},
    )
    torch.testing.assert_close(sans.state_dict(), avec.state_dict(), rtol=0, atol=0)
    assert [bilan["learning_rate"] for bilan in bilans] == [None, 0.1, 0.1, 0.1]


def test_weight_decay():
    """2. Sans gradient, SGD retire learning rate × weight_decay × poids."""
    poids = torch.nn.Parameter(torch.ones(1))
    optimizer = creer_optimiseur(
        dict(optimizer="sgd", learning_rate=0.1,
             optimizer_params={"weight_decay": 0.5}),
        [{"params": [poids]}],
    )
    poids.grad = torch.zeros(1)
    optimizer.step()
    # 1 - 0,1 × 0,5 × 1 = 0,95
    assert poids.item() == pytest.approx(0.95)


def test_cosinus(donnees):
    """3. Sur deux époques, utiliser le taux initial puis sa moitié."""
    _, bilans = entrainer(donnees, 2, lr_scheduler=COSINUS,
                          lr_scheduler_params={"T_max": 2})
    # (1 + cos(π/2)) / 2 = 0,5 après une époque. Le bilan initial n'apprend pas.
    assert bilans[0]["learning_rate"] is None
    taux = [bilan["learning_rate"] for bilan in bilans[1:]]
    assert taux == pytest.approx([0.1, 0.05])


def test_cosinus_et_gel(donnees, monkeypatch):
    """4. Avec un gel de 0,9, l'AE reste dix fois plus lent à chaque époque."""
    taux = []
    original = Modele._entrainer_epoque

    def relever(modele, dataset, batch_size, optimizer, *reste):
        taux.append([groupe["lr"] for groupe in optimizer.param_groups])
        return original(modele, dataset, batch_size, optimizer, *reste)

    monkeypatch.setattr(WorldModel, "_entrainer_epoque", relever)
    entrainer(donnees, 2, gel=0.9, lr_scheduler=COSINUS,
              lr_scheduler_params={"T_max": 2})
    # Dynamique, encodeur puis décodeur.
    assert taux == [pytest.approx([0.1, 0.01, 0.01]),
                    pytest.approx([0.05, 0.005, 0.005])]


def test_optimiseur_par_chemin():
    """5. Créer une classe de PyTorch absente des noms courts."""
    optimizer = creer_optimiseur(
        dict(optimizer="torch.optim.RMSprop", learning_rate=0.1),
        [{"params": [torch.nn.Parameter(torch.ones(1))]}],
    )
    assert type(optimizer) is torch.optim.RMSprop
    assert optimizer.param_groups[0]["lr"] == 0.1
