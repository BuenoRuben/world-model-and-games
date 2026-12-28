"""Contrôler la boucle d'apprentissage et la mémorisation sur CPU."""

from unittest.mock import patch

import pytest
import torch

from models.autoencoders import AutoencodeurConvolutif
from utils.device import choisir_device


@pytest.fixture(autouse=True)
def isoler_calcul():
    """Limiter le coût des petits tenseurs et restaurer l'état CPU après chaque cas."""
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            yield
    finally:
        torch.set_num_threads(threads)


class Images:
    """Dataset minimal avec une seule image par historique."""

    def __init__(self, images):
        """Conserver les exemples sous la forme (N, historique, C, H, W)."""
        self.images = images.reshape(-1, 1, 1, 8, 8)

    def batchs_historiques(self, batch_size, rng=None):
        """Mélanger uniquement à l'entraînement avec le générateur fourni."""
        images = self.images
        if rng is not None:
            images = images[rng.permutation(len(images))]
        yield from images.split(batch_size)


@pytest.fixture
def donnees():
    """Huit images binaires distinctes pour deux batchs complets et un de deux."""
    return Images(torch.eye(8).unsqueeze(1).expand(8, 8, 8))


def entrainer_ae(modele, entrainement, validation, config):
    """Lancer la boucle commune avec les sections de la configuration de test."""
    return modele.entrainer(
        entrainement, validation, config["autoencodeur"], config["entrainement"]
    )


def creer_modele(config):
    """Initialiser l'AE de référence pour une image monochrome de 8 × 8."""
    return AutoencodeurConvolutif((1, 8, 8), config["autoencodeur"])


@pytest.mark.parametrize("choix, disponible, attendu", [
    ("auto", True, "cuda"),
    ("auto", False, "cpu"),
    ("cpu", True, "cpu"),
])
def test_device(choix, disponible, attendu):
    """Vérifier la sélection sans nécessiter de GPU sur la CI."""
    with patch("torch.cuda.is_available", return_value=disponible):
        assert choisir_device(choix) == torch.device(attendu)


def test_cuda_indisponible():
    """Signaler un choix explicite de CUDA impossible à satisfaire."""
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="CUDA"):
            choisir_device("cuda")


@pytest.mark.parametrize("optimizer", ["adam", "adamw", "sgd"])
@pytest.mark.parametrize("loss", ["binary_cross_entropy", "mse"])
def test_mise_a_jour(config_ae, donnees, optimizer, loss):
    """Chaque combinaison doit modifier les poids des deux blocs."""
    config_ae["autoencodeur"].update(optimizer=optimizer, epochs=1)
    config_ae["entrainement"]["loss"] = loss
    modele = creer_modele(config_ae)
    avant = {nom: p.detach().clone() for nom, p in modele.named_parameters()}
    _, bilan = entrainer_ae(modele, donnees, donnees, config_ae)
    assert torch.isfinite(torch.tensor(bilan["train_loss"]))
    modifies = {nom.split(".")[0] for nom, p in modele.named_parameters()
                if not torch.equal(avant[nom], p)}
    assert modifies == {"encodeur", "decodeur"}


def test_rythme_des_mises_a_jour(config_ae, donnees):
    """Trois époques de trois batchs, avec validation dès l'époque zéro."""
    config_ae["autoencodeur"]["epochs"] = 3
    modele = creer_modele(config_ae)
    mises_a_jour = []
    original = torch.optim.Adam.step

    def compter(optimizer, *args, **kwargs):
        """Compter les appels effectifs en exécutant le vrai pas d'Adam."""
        mises_a_jour.append(1)
        return original(optimizer, *args, **kwargs)

    with patch.object(torch.optim.Adam, "step", compter):
        parcours = entrainer_ae(modele, donnees, donnees, config_ae)
        for epoch, bilan in zip(range(4), parcours, strict=True):
            assert bilan["epoch"] == epoch
            assert len(mises_a_jour) == 3 * epoch
            assert "modele" in bilan
            assert (bilan["train_loss"] is None) == (epoch == 0)
            for reference in ("copie", "noir"):
                assert (reference in bilan) == (epoch == 0)


def test_loss_non_finie(config_ae, donnees):
    """Détecter NaN pendant l'entraînement avant la première mise à jour."""
    config_ae["entrainement"]["loss"] = "mse"
    modele = creer_modele(config_ae)
    invalides = Images(torch.full((8, 8), float("nan")))
    with patch.object(torch.optim.Adam, "step") as mise_a_jour:
        with pytest.raises(FloatingPointError, match="Loss non finie"):
            list(entrainer_ae(modele, invalides, donnees, config_ae))
        mise_a_jour.assert_not_called()


def test_reproductibilite(config_ae, donnees):
    """Rejouer les mêmes mises à jour CPU et exclure les durées de la comparaison."""
    def lancer():
        """Réinitialiser les poids et le mélange à chaque lancement."""
        torch.random.default_generator.manual_seed(config_ae["entrainement"]["graine"])
        modele = creer_modele(config_ae)
        bilans = list(entrainer_ae(modele, donnees, donnees, config_ae))
        for bilan in bilans:
            del bilan["secondes"]
        return modele.state_dict(), bilans

    torch.testing.assert_close(lancer(), lancer())


@pytest.mark.parametrize("motif", ["noir", "blanc", "carre", "balle"])
def test_memorisation(config_ae, motif):
    """Mémoriser une seule image et retrouver chaque pixel après seuillage à 0,5."""
    image = torch.zeros(8, 8)
    if motif == "blanc":
        image.fill_(1)
    elif motif == "carre":
        image[2:6, 2:6] = 1
    elif motif == "balle":
        image[3:5, 5:7] = 1
    exemple = Images(image)
    config_ae["autoencodeur"].update(batch_size=1, epochs=100)
    modele = creer_modele(config_ae)
    for _ in entrainer_ae(modele, exemple, exemple, config_ae):
        pass
    with torch.no_grad():
        prediction = modele(exemple.images)
    assert torch.equal(prediction >= 0.5, exemple.images.bool())
