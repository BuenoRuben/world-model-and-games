"""Vérifier les deux modes de l’autoencodeur sans entraînement."""

import pytest
import torch
from torch import nn

from models.autoencoders import AutoencodeurConvolutif


PONG = (1, 48, 64)


@pytest.fixture
def config():
    """Recréer les réglages de référence sans dépendre du pipeline personnel."""
    return {
        "architecture": "conv",
        "encodage": "separe",
        "dimension_latente": 8,
        "encodeur": {
            "activation_linear": "identity",
            "canaux": [4, 8, 16],
            "kernel_size": [4, 4, 4],
            "stride": [2, 2, 2],
            "padding": [1, 1, 1],
            "activation": ["relu", "relu", "relu"],
        },
        "decodeur": {
            "activation_linear": "identity",
            "canaux": [8, 4, "auto"],
            "kernel_size": [4, 4, 4],
            "stride": [2, 2, 2],
            "padding": [1, 1, 1],
            "activation": ["relu", "relu", "sigmoid"],
        },
    }


@pytest.fixture
def sans_convolutions(config):
    """Ne conserver que les projections linéaires et leur activation."""
    for bloc in ("encodeur", "decodeur"):
        for cle in ("canaux", "kernel_size", "stride", "padding", "activation"):
            config[bloc][cle] = []
    config["decodeur"]["activation_linear"] = "sigmoid"
    return config


@pytest.mark.parametrize("entree, latent", [
    # Une image isolée de Pong, par exemple pour examiner sa reconstruction.
    pytest.param(PONG, (8,), id="pong"),
    # Un autre jeu en couleur vérifie que la résolution de Pong n’est pas imposée.
    pytest.param((3, 64, 96), (8,), id="rgb"),
    # Un historique de dix images tel que le fournit un élément du dataset.
    pytest.param((10, 1, 48, 64), (10, 8), id="historique"),
    # Un batch d’entraînement regroupe quatre historiques de dix images.
    pytest.param((4, 10, 1, 48, 64), (4, 10, 8), id="batch"),
])
def test_dimensions(config, entree, latent):
    """Remplacer les axes de chaque image par un vecteur puis les restaurer."""
    modele = AutoencodeurConvolutif(entree[-3:], config)
    codes = modele.encoder(torch.zeros(entree))
    assert codes.shape == latent
    assert modele.decoder(codes).shape == entree


def test_canaux_auto_plusieurs_images_rgb(config):
    """Distinguer les trois canaux RGB des axes du batch et de l’historique."""
    modele = AutoencodeurConvolutif((3, 64, 96), config)
    # Deux historiques de cinq images, chacun décrit par cinq vecteurs.
    images = modele.decoder(torch.zeros(2, 5, 8))
    assert images.shape == (2, 5, 3, 64, 96)


def test_dimension_latente_configurable(config):
    """Réduire le latent à trois composantes sans changer la résolution."""
    config["dimension_latente"] = 3
    modele = AutoencodeurConvolutif(PONG, config)
    code = modele.encoder(torch.zeros(PONG))
    assert code.shape == (3,)
    assert modele.decoder(code).shape == PONG


def test_projections_seules(sans_convolutions):
    """Relier directement les 3 072 pixels de Pong aux trois valeurs latentes."""
    sans_convolutions["dimension_latente"] = 3
    modele = AutoencodeurConvolutif(PONG, sans_convolutions)
    projections = []
    for couche in modele.modules():
        assert not isinstance(couche, (nn.Conv2d, nn.ConvTranspose2d))
        if isinstance(couche, nn.Linear):
            projections.append((couche.in_features, couche.out_features))
    assert projections == [(3072, 3), (3, 3072)]
    assert modele(torch.zeros(PONG)).shape == PONG


@pytest.mark.parametrize("bloc", ["encodeur", "decodeur"])
def test_listes_incompletes(config, bloc):
    """Refuser trois couches avec seulement deux strides avant toute troncature."""
    config[bloc]["stride"] = [2, 2]
    with pytest.raises(ValueError, match=rf"{bloc}.*longueur"):
        AutoencodeurConvolutif(PONG, config)


def test_resolution_incompatible(config):
    """Détecter à la construction le parcours 6×8 → 7×9 → 14×18 → 28×36."""
    config["decodeur"]["stride"] = [1, 2, 2]
    with pytest.raises(ValueError, match=r"28, 36.*48, 64"):
        AutoencodeurConvolutif(PONG, config)


def test_dimension_latente_nulle(config):
    """Refuser une représentation vide."""
    config["dimension_latente"] = 0
    with pytest.raises(ValueError, match="dimension_latente"):
        AutoencodeurConvolutif(PONG, config)


def test_activation_convolutive_inconnue(config):
    """Identifier la deuxième convolution dont l’activation est inconnue."""
    config["encodeur"]["activation"][1] = "inconnue"
    with pytest.raises(ValueError, match="encodeur, couche 2.*inconnue"):
        AutoencodeurConvolutif(PONG, config)


def test_activation_lineaire_inconnue(config):
    """Identifier la projection dont l’activation est inconnue."""
    config["decodeur"]["activation_linear"] = "inconnue"
    with pytest.raises(ValueError, match=r"decodeur\.activation_linear.*inconnue"):
        AutoencodeurConvolutif(PONG, config)


def test_architecture_asymetrique(config):
    """Revenir de 6×8 à 48×64 en deux étapes de facteurs quatre puis deux."""
    config["decodeur"].update(
        canaux=[4, "auto"], kernel_size=[4, 4], stride=[4, 2],
        padding=[0, 1], activation=["relu", "sigmoid"],
    )
    modele = AutoencodeurConvolutif(PONG, config)
    assert modele(torch.zeros(PONG)).shape == PONG


def test_encodage_independant(config):
    """Retrouver les codes du noir et du blanc à leur position dans l’historique."""
    modele = AutoencodeurConvolutif(PONG, config)
    images = torch.stack([torch.zeros(PONG), torch.ones(PONG)])
    ensemble = modele.encoder(images)
    separes = torch.stack([modele.encoder(image) for image in images])
    torch.testing.assert_close(ensemble, separes, atol=1e-6, rtol=1e-5)


def test_forward(config):
    """Enchaîner l’encodeur et le décodeur sans autre transformation."""
    modele = AutoencodeurConvolutif(PONG, config)
    image = torch.ones(PONG)
    torch.testing.assert_close(modele(image), modele.decoder(modele.encoder(image)))


def verifier_sortie_a_poids_nuls(config, attendu):
    """Isoler l’activation finale en lui fournissant exactement zéro."""
    modele = AutoencodeurConvolutif(PONG, config)
    for parametre in modele.parameters():
        nn.init.zeros_(parametre)
    assert torch.equal(modele(torch.ones(PONG)), torch.full(PONG, attendu))


@pytest.mark.parametrize("activation, attendu", [("sigmoid", 0.5), ("identity", 0.0)])
def test_activation_finale(config, activation, attendu):
    """Vérifier sigmoid(0) = 1/2 ou identity(0) = 0 sans sigmoid implicite."""
    config["decodeur"]["activation"][-1] = activation
    verifier_sortie_a_poids_nuls(config, attendu)


def test_activation_projection_finale(sans_convolutions):
    """Appliquer la sigmoid à la projection quand elle termine le décodeur."""
    verifier_sortie_a_poids_nuls(sans_convolutions, 0.5)


def test_gradients_bce(config):
    """Vérifier que la BCE atteint chaque paramètre avec des gradients finis."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        modele = AutoencodeurConvolutif(PONG, config)
    images = torch.stack([torch.zeros(PONG), torch.ones(PONG)])
    loss = nn.BCELoss()(modele(images), images)
    assert torch.isfinite(loss)
    loss.backward()
    for nom, parametre in modele.named_parameters():
        if parametre.requires_grad:
            assert parametre.grad is not None, nom
            assert torch.isfinite(parametre.grad).all(), nom


def test_conjoint_par_defaut_rgb(config):
    """Deux images RGB doublent les canaux aux extrémités, pas le latent."""
    del config["encodage"]
    config["dimension_latente"] = 64
    modele = AutoencodeurConvolutif((3, 48, 64), config, longueur_historique=2)
    images = torch.zeros(4, 2, 3, 48, 64)
    z = modele.encoder(images)
    assert modele.encodeur[0][0].in_channels == 6
    assert modele.decodeur[-1][-2].out_channels == 6
    assert z.shape == (4, 64)
    assert modele.decoder(z).shape == images.shape


def test_conjoint_une_image(config):
    """Même à T=1, restituer l’axe temporel de chaque fenêtre."""
    config["encodage"] = "conjoint"
    modele = AutoencodeurConvolutif(PONG, config, longueur_historique=1)
    images = torch.zeros(3, 1, *PONG)
    z = modele.encoder(images)
    assert z.shape == (3, 8)
    assert modele.decoder(z).shape == images.shape


def test_ordre_canaux_conjoint(sans_convolutions):
    """Isoler l’ordre des canaux avec deux projections identité sans activation."""
    sans_convolutions.update(encodage="conjoint", dimension_latente=4)
    sans_convolutions["decodeur"]["activation_linear"] = "identity"
    modele = AutoencodeurConvolutif((2, 1, 1), sans_convolutions, longueur_historique=2)
    for couche in modele.modules():
        if isinstance(couche, nn.Linear):
            nn.init.eye_(couche.weight)
            nn.init.zeros_(couche.bias)
    images = torch.tensor([[[[1.]], [[2.]]], [[[3.]], [[4.]]]])
    z = torch.tensor([1., 2., 3., 4.])
    assert torch.equal(modele.encoder(images), z)
    assert torch.equal(modele.decoder(z), images)


def test_conjoint_longueur_incompatible(config):
    """Refuser trois images quand le réseau en attend deux."""
    config["encodage"] = "conjoint"
    modele = AutoencodeurConvolutif(PONG, config, longueur_historique=2)
    with pytest.raises(ValueError, match="Forme d’image"):
        modele.encoder(torch.zeros(3, *PONG))


def test_conjoint_sortie_rgb_incomplete(config):
    """Détecter dès la construction un décodeur limité à une seule image RGB."""
    config["encodage"] = "conjoint"
    config["decodeur"]["canaux"][-1] = 3
    with pytest.raises(ValueError, match="Sortie du décodeur"):
        AutoencodeurConvolutif((3, 48, 64), config, longueur_historique=2)


def test_gradient_latent_decodeur_fige(sans_convolutions):
    """6.7. La somme des sorties de l’identité dérive à un pour chaque entrée."""
    sans_convolutions["dimension_latente"] = 4
    sans_convolutions["decodeur"]["activation_linear"] = "identity"
    modele = AutoencodeurConvolutif((1, 2, 2), sans_convolutions)
    nn.init.eye_(modele.decodeur[0].weight)
    nn.init.zeros_(modele.decodeur[0].bias)
    modele.fige = True
    z = torch.tensor([1., 2., 3., 4.], requires_grad=True)
    perte = modele.decoder(z).sum()
    assert perte.item() == 10
    perte.backward()
    assert torch.equal(z.grad, torch.ones(4))
    assert all(p.grad is None for p in modele.parameters())
