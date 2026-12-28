"""Contrôler l'apprentissage de la dynamique sur des images d'un seul pixel."""

import json
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from models.autoencoders import AutoencodeurConvolutif
from models.base import Modele
from models.dynamiques import MLP
from models.world_model import WorldModel
from utils.dataset import DatasetEpisodes
from utils.enregistrement import Enregistrement


class Transitions:
    """Fournir un seul batch fixe de fenêtres de deux images d'un pixel."""

    def __init__(self, historiques, commandes, cibles):
        """Ajouter les axes de canal, hauteur et largeur aux valeurs des pixels."""
        self.historiques = torch.tensor(historiques).reshape(-1, 2, 1, 1, 1)
        self.commandes = torch.tensor(commandes).reshape(-1, 1)
        self.cibles = torch.tensor(cibles).reshape(-1, 1, 1, 1)

    def batchs_historiques(self, batch_size, rng=None):
        """Servir l'apprentissage de l'AE."""
        yield self.historiques

    def batchs_transitions(self, batch_size, rng=None):
        """Servir l'apprentissage de la dynamique."""
        yield self.historiques, self.commandes, self.cibles


@pytest.fixture
def deux_transitions():
    """Même historique noir. La touche seule rend l'image suivante blanche."""
    return Transitions([[0., 0.], [0., 0.]], [0., 1.], [0., 1.])


def creer_modele(sortie):
    """Encoder chaque pixel dans une coordonnée et partir d'une dynamique nulle."""
    bloc = dict(canaux=[], kernel_size=[], stride=[], padding=[], activation=[])
    ae = AutoencodeurConvolutif((1, 1, 1), dict(
        architecture="conv", encodage="conjoint", dimension_latente=2,
        encodeur=bloc, decodeur=dict(bloc, activation_linear=sortie),
    ), 2)
    dynamique = MLP(2, 2, 1, "conjoint", dict(
        architecture="mlp", mlp=dict(dimensions_cachees=[], activation=[]),
    ))
    with torch.no_grad():
        for couche in (ae.encodeur[-2], ae.decodeur[0]):
            nn.init.eye_(couche.weight)
            nn.init.zeros_(couche.bias)
        for parametre in dynamique.parameters():
            nn.init.zeros_(parametre)
    return WorldModel(ae, dynamique)


def configuration(epochs):
    """Partager les mêmes réglages entre les deux apprentissages."""
    reglages = dict(optimizer="adam", learning_rate=0.1, batch_size=2,
                    epochs=epochs, patience=epochs)
    return dict(autoencodeur=reglages, dynamique=reglages,
                entrainement=dict(loss="binary_cross_entropy", graine=42))


def test_apprentissage(deux_transitions):
    """1. Diviser la BCE par deux exige de tenir compte de la touche."""
    modele = creer_modele("sigmoid")
    modele.autoencodeur.fige = True
    bilans = [bilan["modele"]["bce"] for _, bilan in modele.entrainer(
        deux_transitions, deux_transitions, configuration(100)
    )]
    # Une sortie de 0,5 partout donne -log(0,5) = 0,6931. Sans la touche,
    # les deux exemples sont identiques et la BCE ne peut pas descendre plus bas.
    assert bilans[0] == pytest.approx(0.6931, abs=1e-4)
    assert bilans[-1] < 0.6931 / 2


def test_seule_la_dynamique_change(deux_transitions):
    """2. Après son propre apprentissage, l'AE est figé sans intervention."""
    modele = creer_modele("sigmoid")
    for composant, bilan in modele.entrainer(
        deux_transitions, deux_transitions, configuration(1)
    ):
        if composant == "dynamique" and bilan["epoch"] == 0:
            avant = deepcopy(modele.state_dict())
    apres = modele.state_dict()
    modifies = {nom.split(".")[0] for nom in avant
                if not torch.equal(avant[nom], apres[nom])}
    assert modifies == {"dynamique"}


def test_batchs_entre_deux_episodes(tmp_path):
    """3. Un batch de trois réunit deux matchs sans mélanger leurs historiques."""
    dossier = tmp_path / "dataset"
    (dossier / "commandes").mkdir(parents=True)
    episodes = []
    for graine, transitions in ((1, 2), (2, 3)):
        # Un pixel allumé différent par image identifie le match et l'instant.
        images = np.zeros((transitions + 1, 1, 4, 4), dtype=np.uint8)
        for instant in range(transitions + 1):
            images[instant, 0, graine, instant] = 1
        # Les touches a et z alternent, pour repérer un décalage d'un pas.
        commandes = np.eye(2, dtype=np.bool_)[np.arange(transitions) % 2]
        touches = [["a"] if a else ["z"] for a, _ in commandes]
        fichier = Enregistrement("demo", {}, graine, touches, images).sauvegarder(
            tmp_path / "collecte"
        )
        np.savez_compressed(dossier / "commandes" / fichier.name, commandes=commandes)
        episodes.append(dict(fichier=fichier.name, graine=graine,
                             transitions=transitions))
    (dossier / "partitions.json").write_text(json.dumps(dict(
        version=2, collecte="../collecte", jeu="demo", longueur_historique=2,
        touches=["a", "z"], forme_image=[1, 4, 4], pixel_min=0, pixel_max=1,
        partitions=dict(entrainement=episodes, validation=[], test=[]),
    )), encoding="utf-8")
    dataset = DatasetEpisodes(dossier, "entrainement")

    batchs = list(dataset.batchs_transitions(3))
    assert [len(historique) for historique, _, _ in batchs] == [3, 2]
    lus_en_batchs = [torch.cat(tenseurs) for tenseurs in zip(*batchs)]
    lus_un_par_un = [torch.stack(tenseurs)
                     for tenseurs in zip(*(dataset[i] for i in range(5)))]
    for obtenu, attendu in zip(lus_en_batchs, lus_un_par_un, strict=True):
        assert torch.equal(obtenu, attendu)


def test_references():
    """4. L'historique va du blanc au noir, puis l'image suivante est blanche."""
    donnees = Transitions([[1., 0.]], [0.], [1.])
    bilan = creer_modele("identity").evaluer(donnees, 1, references=True)
    assert set(bilan) == {"modele", "copie", "autoencodeur"}
    # PyTorch limite log(0) à -100, d'où une BCE de 100 pour un pixel opposé.
    assert bilan["copie"] == {"bce": 100, "mse": 1, "mae": 1}
    assert bilan["autoencodeur"] == {"bce": 0, "mse": 0, "mae": 0}


def test_meilleurs_poids_restaures(deux_transitions):
    """5. Le meilleur score est à l'époque 2, avant une dernière mise à jour."""
    scores = [0.5, 0.4, 0.3, 0.35]
    poids = []

    def imposer(modele, *args, **kwargs):
        """Remplacer la BCE de validation et conserver les poids de l'époque."""
        mesures = Modele.evaluer(modele, *args, **kwargs)
        mesures["modele"]["bce"] = scores[len(poids)]
        poids.append(deepcopy(modele.state_dict()))
        return mesures

    modele = creer_modele("sigmoid")
    modele.autoencodeur.fige = True
    with patch.object(WorldModel, "evaluer", autospec=True, side_effect=imposer):
        for _ in modele.entrainer(deux_transitions, deux_transitions,
                                  configuration(3)):
            pass
    couche = "dynamique.reseau.0.weight"
    assert not torch.equal(poids[2][couche], poids[3][couche])
    torch.testing.assert_close(modele.state_dict(), poids[2], rtol=0, atol=0)
