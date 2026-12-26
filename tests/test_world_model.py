"""Vérifier le MLP et la prédiction à un pas sur CPU avec des poids contrôlés."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.autoencoders import AutoencodeurConvolutif
from models.dynamiques import MLP
from models.world_model import WorldModel


def config_ae(mode, dimension):
    """Conserver uniquement les projections linéaires de l'AE."""
    bloc = dict(canaux=[], kernel_size=[], stride=[], padding=[], activation=[])
    return dict(architecture="conv", encodage=mode, dimension_latente=dimension,
                encodeur=bloc.copy(), decodeur=bloc.copy())


def config_mlp(**options):
    """Partir d'une projection directe à sortie libre."""
    mlp = dict(dimensions_cachees=[], activation=[], activation_sortie="identity")
    return {"architecture": "mlp", "mlp": {**mlp, **options}}


def test_architecture():
    """4. Un latent conjoint de deux valeurs et trois touches donnent cinq entrées."""
    config = config_mlp(dimensions_cachees=[4, 3], activation=["relu", "tanh"])
    reseau = MLP(2, 2, 3, "conjoint", config).reseau
    assert [type(c) for c in reseau] == [
        nn.Linear, nn.ReLU, nn.Linear, nn.Tanh, nn.Linear, nn.Identity,
    ]
    formes = [tuple(reseau[i].weight.shape) for i in (0, 2, 4)]
    assert formes == [(4, 5), (3, 4), (2, 3)]


def test_projection_directe():
    """5. Concaténer du plus ancien au plus récent, puis toutes les touches."""
    modele = MLP(2, 2, 3, "separe", config_mlp())
    with torch.no_grad():
        modele.reseau[0].weight.copy_(torch.tensor([
            [1, 2, 3, 4, 5, 6, 7],
            [0, 0, 0, 0, 0, 1, -1],
        ]))
        modele.reseau[0].bias.zero_()
    sortie = modele(torch.tensor([[[1., 2.], [3., 4.]]]), torch.tensor([[1., 0., 1.]]))
    # 1 + 4 + 9 + 16 + 5 + 0 + 7 = 42. La seconde coordonnée reste négative.
    assert torch.equal(sortie, torch.tensor([[42., -1.]]))


@pytest.mark.parametrize("options, erreur", [
    (dict(dimensions_cachees=[4, 3], activation=["relu"]), "même longueur"),
    (dict(dimensions_cachees=[0], activation=["relu"]), "entier positif"),
    (dict(activation_sortie="inconnue"), "activation inconnue"),
], ids=["listes", "largeur", "activation"])
def test_configuration_invalide(options, erreur):
    """6 à 8. Signaler les réglages incohérents dès la construction."""
    with pytest.raises(ValueError, match=erreur):
        MLP(2, 2, 3, "conjoint", config_mlp(**options))


def test_commande_incomplete():
    """9. Refuser deux touches pour un vocabulaire de trois."""
    modele = MLP(2, 2, 3, "conjoint", config_mlp())
    with pytest.raises(ValueError, match="nombre de commandes"):
        modele(torch.zeros(1, 2), torch.tensor([[1., 0.]]))


@pytest.mark.parametrize("dimension, mode, longueur, erreur", [
    (3, "conjoint", 2, "Dimensions latentes"),
    (2, "separe", 2, "Encodages"),
    (2, "conjoint", 3, "Longueurs d'historique"),
], ids=["dimension", "encodage", "historique"])
def test_assemblage_incompatible(dimension, mode, longueur, erreur):
    """10 à 12. Isoler un désaccord entre les réseaux avant toute prédiction."""
    ae = AutoencodeurConvolutif((1, 1, 1), config_ae("conjoint", 2), 2)
    dynamique = MLP(dimension, longueur, 3, mode, config_mlp())
    with pytest.raises(ValueError, match=erreur):
        WorldModel(ae, dynamique)


def modele_identite(mode, longueur):
    """Transmettre les pixels sans modification et initialiser le MLP à zéro."""
    dimension = longueur if mode == "conjoint" else 1
    ae = AutoencodeurConvolutif((1, 1, 1), config_ae(mode, dimension), longueur)
    dynamique = MLP(dimension, longueur, 1, mode, config_mlp())
    with torch.no_grad():
        for couche in (ae.encodeur[-2], ae.decodeur[0]):
            nn.init.eye_(couche.weight)
            couche.bias.zero_()
        dynamique.reseau[0].weight.zero_()
        dynamique.reseau[0].bias.zero_()
    return WorldModel(ae, dynamique)


@pytest.mark.parametrize("mode", ["conjoint", "separe"])
def test_image_suivante(mode):
    """13 et 14. Garder la nouvelle image continue de chaque exemple du batch."""
    modele = modele_identite(mode, 2)
    projection = modele.dynamique.reseau[0]
    with torch.no_grad():
        # Pour [0, 1, commande], dernière image = 0,25 + 0,5 × commande.
        projection.weight[-1].copy_(torch.tensor([0., .25, .5]))
        if mode == "conjoint":
            projection.weight[0].copy_(torch.tensor([0., .75, -.5]))
    historiques = torch.tensor([[0., 1.], [0., 1.]]).reshape(2, 2, 1, 1, 1)
    images = modele(historiques, torch.tensor([[0.], [1.]]))
    assert torch.equal(images, torch.tensor([.25, .75]).reshape(2, 1, 1, 1))


def test_gradient_dynamique():
    """15. Le décodeur figé transmet le gradient du pixel au MLP."""
    modele = modele_identite("separe", 1)
    modele.autoencodeur.fige = True
    modele.train()
    image = modele(torch.full((1, 1, 1, 1, 1), 2.), torch.ones(1, 1))
    assert image.item() == 0
    image.sum().backward()
    # La dérivée de 2*w1 + w2 + b vaut (2, 1, 1).
    couche = modele.dynamique.reseau[0]
    assert torch.equal(couche.weight.grad, torch.tensor([[2., 1.]]))
    assert couche.bias.grad.item() == 1
    assert all(p.grad is None for p in modele.autoencodeur.parameters())
    assert not modele.autoencodeur.training
    assert modele.dynamique.training


def test_depuis_config_et_gel():
    """16. Déduire les neuf entrées du dataset puis figer les deux réseaux."""
    dataset = SimpleNamespace(forme_image=(1, 8, 8), longueur_historique=2,
                              vocabulaire=list("abcde"))
    config = dict(autoencodeur=config_ae("separe", 2), dynamique=config_mlp())
    modele = WorldModel.depuis_config(config, dataset)
    dynamique = modele.dynamique
    assert dynamique.longueur_historique == 2
    assert dynamique.nombre_commandes == 5
    assert dynamique.reseau[0].weight.shape == (2, 9)
    modele.fige = True
    for composant in (modele.autoencodeur, dynamique):
        assert composant.fige
        assert not composant.training
