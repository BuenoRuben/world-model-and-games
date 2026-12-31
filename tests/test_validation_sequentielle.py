"""Régressions de la PR 77 sur des épisodes à un pixel."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from models.autoencoders import AutoencodeurConvolutif
from models.world_model import WorldModel
from utils.custom.gatel0rd import GateL0RD
from utils.custom.metrique_simulation_exacte import simulation_exacte
from utils.custom.rnn import GRU, RNN
from utils.custom.transformer import Transformer
from utils.losses import lire_losses
from utils.simulation import Deroulement


class Episodes:
    """Fournir les mêmes images à la validation et à la simulation."""

    longueur_historique = 1
    pixel_min, pixel_max = 0, 1
    vocabulaire = ["x"]

    def __init__(self, *parties):
        """Conserver une image initiale puis une cible par transition."""
        self.episodes = [torch.tensor(p).reshape(-1, 1, 1, 1) for p in parties]

    def batchs_sequences(self, batch_size, longueur):
        """Donner une séquence complète par appel du générateur."""
        for images in self.episodes:
            yield (images[None, :1].float(), torch.zeros(1, len(images) - 1, 1),
                   images[None, 1:].float())

    def lire_episode(self, indice):
        """Rejouer les images binaires sans aucune touche pressée."""
        images = self.episodes[indice]
        return images.byte().numpy(), [[] for _ in images[1:]]


def modele_identite(taille=1, delta=False):
    """Projeter chaque pixel de la fenêtre sur une coordonnée distincte."""
    bloc = dict(canaux=[], kernel_size=[], stride=[], padding=[], activation=[],
                activation_linear="identity")
    ae = AutoencodeurConvolutif((1, 1, 1), dict(
        architecture="conv", encodage="conjoint", dimension_latente=taille,
        encodeur=bloc, decodeur=bloc,
    ), taille)
    for couche in ae.modules():
        if isinstance(couche, nn.Linear):
            nn.init.eye_(couche.weight)
            nn.init.zeros_(couche.bias)
    return WorldModel(ae, GRU(taille, taille, 1, "conjoint", delta)).eval()


def compteur(trace):
    """Recopier le latent et noter le nombre de pas de chaque épisode."""
    def avancer(z, commandes, memoire=None):
        """Incrémenter uniquement la mémoire transmise par le modèle."""
        if memoire is None:
            memoire = z.new_zeros(len(z), 1, 1)
        memoire = memoire + 1
        trace.extend(memoire.flatten().tolist())
        return z, memoire

    return avancer


def test_frontieres():
    """1. La seconde partie ne doit pas hériter du compteur de la première."""
    modele = modele_identite()
    trace = []
    with patch.object(modele.dynamique, "avancer", compteur(trace)):
        modele.evaluer(Episodes([0, 1, 0, 1], [1, 0, 1, 0]), 1)
    assert trace == [1, 2, 3, 1, 2, 3]


def test_parties_inegales():
    """2. Ne pas compter les deux pas de remplissage de la partie courte."""
    modele = modele_identite()
    parties = Episodes([0, 1, 1], [1, 0, 1, 0, 1])
    trace = []
    with patch.object(modele.dynamique, "avancer", compteur(trace)):
        ensemble = modele.evaluer(parties, 2)
        assert trace == [1, 1, 2, 2, 3, 4]
        assert ensemble == modele.evaluer(parties, 1)
    assert ensemble["modele"]["mse"] == pytest.approx(5 / 6)


def test_observations_reelles():
    """3. Une copie exacte de la précédente se trompe une fois ou deux."""
    modele = modele_identite()
    parties = Episodes([0, 1, 1])
    with patch.object(modele.dynamique, "avancer", side_effect=compteur([])) as avance:
        assert modele.evaluer(parties, 1)["modele"]["mse"] == 0.5
        assert [appel.args[0].item() for appel in avance.call_args_list] == [0, 1]
        avance.reset_mock()
        assert simulation_exacte(modele, parties, {}) == 0
        assert [appel.args[0].item() for appel in avance.call_args_list] == [0, 0]


def test_delta_fenetre():
    """4. Comparer les trois coordonnées à la fenêtre suivante, puis extraire 3."""
    modele = modele_identite(3, delta=True)
    nn.init.zeros_(modele.dynamique.sortie.weight)
    nn.init.ones_(modele.dynamique.sortie.bias)
    modele._losses = lire_losses({
        "entrainement": {"loss": "mse"},
        "losses": {"prediction": {"fenetre": True},
                   "consistency": {"fonction": "mse", "lambda": 1}},
    })
    historique = torch.arange(3.).reshape(1, 3, 1, 1, 1)
    commande = torch.zeros(1, 1)
    cible = torch.full((1, 1, 1, 1), 3.)
    _, images, _ = modele.predire(torch.tensor([[0., 1., 2.]]), commande)
    assert images.flatten().tolist() == [1, 2, 3]
    torch.testing.assert_close(modele(historique, commande), cible)
    _, mesures, _ = modele._perte((historique, commande, cible), nn.MSELoss())
    assert mesures["train_loss"] == mesures["train_consistency"] == 0


def test_reencodage():
    """5. Réencoder tous les deux pas sans perdre la mémoire."""
    modele = modele_identite(3)
    depart = torch.zeros(1, 3, 1, 1, 1, dtype=torch.uint8)
    partie = Deroulement(modele, depart, 0, 1, pas_latents=1)
    trace, appels = [], []
    ae = modele.autoencodeur
    with patch.object(modele.dynamique, "avancer", compteur(trace)), \
            patch.object(ae, "encoder", wraps=ae.encoder) as encoder:
        for _ in range(5):
            partie.avancer(torch.zeros(1, 1))
            appels.append(encoder.call_count)
    assert appels == [1, 1, 2, 2, 3]
    assert trace == [1, 2, 3, 4, 5]


def test_contexte():
    """6. Écarter le premier couple et garder la commande du deuxième."""
    modele = Transformer(1, 3, 1, "conjoint", longueur_contexte=2,
                         dimension=2, tetes=1)
    nn.init.eye_(modele.entree.weight)
    nn.init.zeros_(modele.entree.bias)
    contexte = None
    for z, action in [(1., 0.), (2., 1.), (3., 0.)]:
        _, contexte = modele.avancer(torch.tensor([[z]]), torch.tensor([[action]]),
                                     contexte)
    torch.testing.assert_close(contexte, torch.tensor([[[2., 1.], [3., 0.]]]))


def test_statistiques_train():
    """7. Ignorer la validation et conserver le plancher des dimensions constantes."""
    modele = modele_identite(2)
    modele.dynamique.configurer_normalisation("standard")
    train = Episodes()
    # Deux lots distincts pour contrôler le cumul de la variance.
    lots = [torch.tensor([x, 5.]).reshape(1, 2, 1, 1, 1) for x in (1., 3.)]
    train.batchs_historiques = lambda taille: iter(lots)
    modele._statistiques(train, 1)
    validation = Episodes([0, 1])
    validation.batchs_sequences = lambda *args: iter([(
        torch.zeros(1, 2, 1, 1, 1), torch.zeros(1, 1, 1), torch.ones(1, 1, 1, 1, 1)
    )])
    with patch.object(modele.autoencodeur, "encoder",
                      return_value=torch.full((1, 2), 99.)):
        modele.evaluer(validation, 1)
    torch.testing.assert_close(modele.dynamique.moyenne_latents, torch.tensor([2., 5.]))
    recharge = modele_identite(2).dynamique
    recharge.configurer_normalisation("standard")
    recharge.load_state_dict(modele.dynamique.state_dict())
    torch.testing.assert_close(recharge.moyenne_latents, torch.tensor([2., 5.]))
    torch.testing.assert_close(recharge.ecart_latents, torch.tensor([1., 1e-6]),
                               atol=0, rtol=1e-6)


@pytest.mark.parametrize("delta, attendu", [(False, 12.), (True, 16.)])
def test_unites_decodeur(delta, attendu):
    """8 et 9. Sortie 1 en unités standards, soit 10 + 2 ou 14 + 2."""
    modele = modele_identite(delta=delta)
    dynamique = modele.dynamique
    dynamique.configurer_normalisation("standard")
    dynamique.moyenne_latents.fill_(10)
    dynamique.ecart_latents.fill_(2)
    nn.init.zeros_(dynamique.sortie.weight)
    nn.init.ones_(dynamique.sortie.bias)
    with patch.object(dynamique.entree, "forward",
                      wraps=dynamique.entree.forward) as projection:
        _, images, _ = modele.predire(torch.tensor([[14.]]), torch.zeros(1, 1))
    assert projection.call_args.args[0].flatten().tolist() == [2., 0.]
    assert images.item() == attendu


@pytest.mark.parametrize("classe, couches", [(RNN, 2), (GRU, 2), (GateL0RD, 1)])
def test_initialisation_unique(classe, couches):
    """10 à 12. Seul le latent courant initialise toutes les couches une fois."""
    options = {} if classe is GateL0RD else {"couches": couches}
    modele = classe(1, 3, 1, "separe", memoire=3, initialisation_memoire="mlp",
                    **options).eval()
    historique = torch.tensor([1., 2., 3.]).reshape(1, 3, 1).repeat(4, 1, 1)
    commande = torch.zeros(4, 1)
    initialiseur = modele.initialiseur
    with patch.object(initialiseur, "forward", wraps=initialiseur.forward) as init, \
            patch.object(modele, "_lire", wraps=modele._lire) as lecture:
        _, memoire = modele.avancer(historique, commande)
        modele.avancer(historique + 1, commande, memoire)
    init.assert_called_once()
    torch.testing.assert_close(init.call_args.args[0], torch.full((4, 1), 3.))
    h0 = lecture.call_args_list[0].args[1]
    assert h0.shape == (4, couches, 3)
    torch.testing.assert_close(h0, initialiseur(torch.full((4, 1), 3.)))
    torch.testing.assert_close(lecture.call_args_list[1].args[1], memoire)
