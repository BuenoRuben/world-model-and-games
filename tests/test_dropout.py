"""Vérifier où et quand le dropout agit, sur des images de 4 × 4 pixels."""

import pytest
import torch

from models.autoencoders import AutoencodeurConvolutif
from models.dynamiques import MLP
from models.world_model import WorldModel


def creer_modele(encodeur=None, decodeur=None, mlp=None):
    """Deux couches par bloc. None retire la clé dropout de la section."""
    def bloc(canaux, activations, dropout):
        section = dict(canaux=canaux, kernel_size=[1, 1], stride=[1, 1],
                       padding=[0, 0], activation=activations)
        return section if dropout is None else dict(section, dropout=dropout)

    couches = dict(dimensions_cachees=[8, 8], activation=["relu", "relu"])
    if mlp is not None:
        couches["dropout"] = mlp
    torch.manual_seed(0)
    ae = AutoencodeurConvolutif((1, 4, 4), dict(
        architecture="conv", encodage="conjoint", dimension_latente=2,
        encodeur=bloc([8, 8], ["relu", "relu"], encodeur),
        decodeur=bloc([8, "auto"], ["relu", "sigmoid"], decodeur),
    ), 1)
    dynamique = MLP(2, 1, 1, "conjoint", dict(architecture="mlp", mlp=couches))
    return WorldModel(ae, dynamique)


def test_coupe_hors_entrainement():
    """1. Le dropout varie à l'entraînement et disparaît en évaluation."""
    modele = creer_modele([0.5, 0.5], [0.5, 0], [0.5, 0.5])
    modele._preparer_bruit({"bruit_latent": 0.5, "graine": 42})
    images = torch.ones(16, 1, 1, 4, 4)
    touches = torch.ones(16, 1)
    assert not torch.equal(modele.train()(images, touches), modele(images, touches))
    # La simulation appelle ce même modèle en évaluation : le bruit, encore
    # réglé à 0,5, ne doit pas y apparaître non plus.
    assert torch.equal(modele.eval()(images, touches), modele(images, touches))


@pytest.mark.parametrize("dropout", [None, [0, 0]], ids=["absent", "zero"])
def test_noms_des_poids(dropout):
    """2 et 3. Garder les noms des modèles sauvegardés avant le dropout."""
    noms = {nom.removesuffix(".weight") for nom in
            creer_modele(dropout, dropout, dropout).state_dict()
            if nom.endswith(".weight")}
    # Une activation suit chaque couche, d'où les numéros pairs.
    assert noms == {
        "autoencodeur.encodeur.0.0", "autoencodeur.encodeur.0.2",
        "autoencodeur.encodeur.2",
        "autoencodeur.decodeur.0",
        "autoencodeur.decodeur.3.0", "autoencodeur.decodeur.3.2",
        "dynamique.reseau.0", "dynamique.reseau.2", "dynamique.reseau.4",
    }


@pytest.mark.parametrize("dropouts, erreur", [
    (dict(mlp=[0, 1]), "dynamique.mlp.dropout : 0 <= p < 1"),
    (dict(encodeur=[0.1]), "autoencodeur.encodeur.dropout attend une liste de 2"),
    (dict(decodeur=[0, 0.1]), "produit l'image"),
], ids=["p_egal_1", "liste_courte", "image_de_sortie"])
def test_dropout_invalide(dropouts, erreur):
    """4 à 6. Nommer le réglage fautif dès la construction."""
    with pytest.raises(ValueError, match=erreur):
        creer_modele(**dropouts)
