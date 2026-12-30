"""Vérifier chaque loss et leur somme sur des images d'un pixel."""

from math import exp, log

import pytest
import torch
from torch import nn

from models.autoencoders import AutoencodeurConvolutif
from models.dynamiques import MLP
from models.world_model import WorldModel
from tests.test_dropout import creer_modele as creer_modele_dropout
from tests.test_entrainer_dynamique import Transitions, creer_modele
from utils.losses import lire_losses, mse_normalisee, mse_normalisee_commune


def choisir(modele, prediction=1, reconstruction=1, consistency=0):
    """Appliquer les lambda comme le ferait la section [losses]."""
    bce = "binary_cross_entropy"
    modele._losses = lire_losses({"losses": {
        "prediction": {"lambda": prediction, "fonction": bce},
        "reconstruction": {"lambda": reconstruction, "fonction": bce},
        "consistency": {"lambda": consistency},
    }})
    return modele


@pytest.fixture
def batch():
    """Un historique noir suivi de noir, un blanc suivi de blanc."""
    donnees = Transitions([[0., 0.], [1., 1.]], [0., 1.], [0., 1.])
    return next(donnees.batchs_transitions(2))


def test_somme_ponderee(batch):
    """1. Additionner 2 × prédiction + 3 × reconstruction + 0,5 × cohérence."""
    modele = choisir(creer_modele("sigmoid"), 2, 3, 0.5)
    with torch.no_grad():
        # Poids nuls : la dynamique prédit toujours le latent (0,5, -0,5).
        modele.dynamique.reseau[0].bias.copy_(torch.tensor([0.5, -0.5]))
    total, suivies, _ = modele._perte(batch, nn.BCELoss())

    def sigmoide(x):
        return 1 / (1 + exp(-x))

    # Les cibles sont 0 puis 1. Le décodeur applique une sigmoïde au latent.
    prediction = -(log(1 - sigmoide(-0.5)) + log(sigmoide(-0.5))) / 2
    reconstruction = -(log(1 - sigmoide(0)) + log(sigmoide(1))) / 2
    # Latents cibles (0, 0) et (1, 1), de variance 0,25 par coordonnée. Écarts
    # quadratiques moyens : 0,25 puis (0,25 + 2,25) / 2. (1 + 5) / 2 = 3.
    coherence = 3
    assert suivies["train_loss"].item() == pytest.approx(prediction)
    assert suivies["train_reconstruction"].item() == pytest.approx(reconstruction)
    assert suivies["train_consistency"].item() == pytest.approx(coherence)
    attendu = 2 * prediction + 3 * reconstruction + 0.5 * coherence
    assert total.item() == pytest.approx(attendu)


@pytest.mark.parametrize("coefficient, fige", [(0, False), (1, True)],
                         ids=["lambda_nul", "ae_fige"])
def test_sans_reconstruction(batch, coefficient, fige):
    """2. Ne compter que la prédiction si la reconstruction est inutile."""
    modele = choisir(creer_modele("sigmoid"), reconstruction=coefficient)
    modele.autoencodeur.fige = fige
    total, suivies, _ = modele._perte(batch, nn.BCELoss())
    assert set(suivies) == {"train_loss"}
    assert total.item() == suivies["train_loss"].item()


@pytest.mark.parametrize("echelle", [1, 100])
def test_coherence_en_ecarts_types(echelle):
    """3. Un décalage d'un écart-type vaut 1, quelle que soit l'échelle."""
    # Écarts-types de 1 et 10 par coordonnée.
    cible = echelle * torch.tensor([[0., 0.], [2., 20.]])
    predit = cible + echelle * torch.tensor([1., 10.])
    assert mse_normalisee(predit, cible).tolist() == [pytest.approx([1, 1])] * 2


def test_coherence_a_l_echelle_commune():
    """3 bis. Diviser tous les écarts par la même variance moyenne."""
    # Variances de 9 et 1, donc 5 en moyenne. Écarts de 1 et 2 : 1 / 5 et 4 / 5.
    cible = torch.tensor([[0., 0.], [6., 2.]])
    ecarts = mse_normalisee_commune(cible + torch.tensor([1., 2.]), cible)
    assert ecarts.tolist() == [pytest.approx([0.2, 0.8])] * 2


@pytest.mark.parametrize("encodage, attendu", [
    ("conjoint", [[2., 3.], [5., 6.]]), ("separe", [[3.], [6.]]),
])
def test_latent_cible(encodage, attendu):
    """4. Encoder la fenêtre décalée en conjoint, la nouvelle image en séparé."""
    dimension = len(attendu[0])
    bloc = dict(canaux=[], kernel_size=[], stride=[], padding=[], activation=[])
    ae = AutoencodeurConvolutif((1, 1, 1), dict(
        architecture="conv", encodage=encodage, dimension_latente=dimension,
        encodeur=bloc, decodeur=bloc,
    ), 2)
    with torch.no_grad():
        # Recopier les pixels dans le latent.
        nn.init.eye_(ae.encodeur[-2].weight)
        nn.init.zeros_(ae.encodeur[-2].bias)
    modele = WorldModel(ae, MLP(dimension, 2, 1, encodage, dict(
        architecture="mlp", mlp=dict(dimensions_cachees=[], activation=[]))))
    historiques = torch.tensor([[1., 2.], [4., 5.]]).reshape(2, 2, 1, 1, 1)
    suivantes = torch.tensor([3., 6.]).reshape(2, 1, 1, 1)
    latents = modele._encoder_prochaines(historiques, suivantes[:, None])
    assert latents[:, 0].tolist() == attendu


def test_cible_sans_bruit_ni_dropout():
    """5. Garder une cible stable pendant l'entraînement."""
    modele = creer_modele_dropout(encodeur=[0.5, 0.5]).train()
    modele._preparer_bruit({"bruit_latent": 0.5, "graine": 42})
    images = torch.rand(16, 1, 1, 4, 4)
    premiere, seconde = (
        modele._encoder_prochaines(images, images) for _ in range(2)
    )
    assert torch.equal(premiere, seconde)
    # Le dropout reste actif pour le reste de la mise à jour.
    assert modele.autoencodeur.training
    assert not torch.equal(modele.autoencodeur.encoder(images), premiere[:, 0])


def test_pas_de_derive(batch):
    """6. Décaler tous les latents ne doit pas réduire la cohérence.

    La dynamique ajoute ici 0,5 au latent. Un décalage de l'encodeur déplace
    donc autant la prédiction que sa cible. Avec une cible détachée, le gradient
    pousserait l'encodeur à fuir sans fin dans la même direction.
    """
    modele = choisir(creer_modele("sigmoid"), 0, 0, 1)
    with torch.no_grad():
        couche = modele.dynamique.reseau[0]
        couche.weight.copy_(torch.tensor([[1., 0., 0.], [0., 1., 0.]]))
        couche.bias.fill_(0.5)
    modele._perte(batch, nn.BCELoss())[0].backward()
    decalage = modele.autoencodeur.encodeur[-2].bias.grad
    torch.testing.assert_close(decalage, torch.zeros(2), rtol=0, atol=1e-5)
    # C'est la dynamique qui doit corriger son écart de 0,5.
    assert couche.bias.grad.min() > 0.1
