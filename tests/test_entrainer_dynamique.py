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


@pytest.fixture
def noir_et_blanc():
    """Un historique noir et un blanc : chaque coordonnée vaut 0 puis 1."""
    return Transitions([[0., 0.], [1., 1.]], [0., 1.], [0., 1.])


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


def configuration(epochs, gel=1):
    """Partager les mêmes réglages entre les deux apprentissages."""
    reglages = dict(optimizer="adam", learning_rate=0.1, batch_size=2,
                    epochs=epochs, patience=epochs)
    ae = dict(reglages, encodeur={"gel": gel}, decodeur={"gel": gel})
    return dict(autoencodeur=ae, dynamique=reglages,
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


def ecarts_un_pas(donnees, gel, *, ae_charge):
    """Entraîner sur un seul batch et relever le mouvement de chaque réseau."""
    modele = creer_modele("sigmoid")
    # Un AE chargé arrive figé, un AE créé est entraînable.
    modele.autoencodeur.fige = ae_charge
    config = configuration(1, gel)
    avant = deepcopy(modele.state_dict())
    phases = [composant for composant, _ in modele.entrainer(donnees, donnees, config)]
    ecarts = {"autoencodeur": 0., "dynamique": 0.}
    for nom, valeur in modele.state_dict().items():
        reseau = nom.split(".")[0]
        ecart = (valeur - avant[nom]).abs().max().item()
        ecarts[reseau] = max(ecarts[reseau], ecart)
    return ecarts, set(phases)


def test_gel_complet(deux_transitions):
    """5. À 1, seule la dynamique bouge."""
    ecarts, _ = ecarts_un_pas(deux_transitions, 1, ae_charge=True)
    assert ecarts["autoencodeur"] == 0
    assert ecarts["dynamique"] > 0


def test_gel_partiel(deux_transitions):
    """6. À 0,9, un pas d'Adam déplace l'AE dix fois moins qu'à 0."""
    libre, _ = ecarts_un_pas(deux_transitions, 0, ae_charge=True)
    lent, _ = ecarts_un_pas(deux_transitions, 0.9, ae_charge=True)
    # Le premier pas d'Adam vaut le learning rate, soit 0,1 puis 0,01.
    assert libre["autoencodeur"] == pytest.approx(0.1, rel=1e-3)
    assert lent["autoencodeur"] == pytest.approx(0.01, rel=1e-3)
    assert lent["dynamique"] == pytest.approx(libre["dynamique"])


def test_sans_gel(deux_transitions):
    """7. À 0, un nouvel AE apprend avec la dynamique, sans phase seul."""
    ecarts, phases = ecarts_un_pas(deux_transitions, 0, ae_charge=False)
    assert phases == {"dynamique"}
    assert ecarts["autoencodeur"] > 0
    assert ecarts["dynamique"] > 0


def apprendre(donnees, gel, **reglages):
    """Faire une mise à jour par phase et renvoyer le modèle et ses bilans."""
    modele = creer_modele("sigmoid")
    config = configuration(1, gel)
    config["entrainement"].update(reglages)
    bilans = [bilan for _, bilan in modele.entrainer(donnees, donnees, config)]
    return modele, bilans


@pytest.mark.parametrize("reglages", [{}, {"bruit_latent": 0}], ids=["absent", "zero"])
def test_sans_bruit(deux_transitions, reglages):
    """8. Sans bruit, l'entraînement mesure la même BCE que la validation."""
    _, (initial, premier) = apprendre(deux_transitions, 0, **reglages)
    # Un seul batch, identique en validation : la loss du premier passage est
    # calculée avec les poids de départ, comme le bilan de l'époque 0.
    assert premier["train_loss"] == pytest.approx(initial["modele"]["bce"], abs=1e-7)


@pytest.mark.parametrize("gel", [0, 1], ids=["ensemble", "ae_puis_dynamique"])
def test_bruit_reproductible(noir_et_blanc, gel):
    """9. La même graine redonne les mêmes poids, différents de ceux sans bruit."""
    premier, second, sans = (
        apprendre(noir_et_blanc, gel, bruit_latent=bruit)[0].state_dict()
        for bruit in (0.5, 0.5, 0)
    )
    torch.testing.assert_close(premier, second, rtol=0, atol=0)
    for reseau in ("autoencodeur", "dynamique"):
        assert any(not torch.equal(premier[nom], sans[nom])
                   for nom in sans if nom.startswith(reseau))


def observer_latents(modele):
    """Relever ce que reçoivent la dynamique et le décodeur, avec le mode du modèle."""
    recus, decodes = [], []
    modele.dynamique.register_forward_pre_hook(
        lambda _, entrees: recus.append((modele.training, entrees[0])))
    modele.autoencodeur.decodeur.register_forward_pre_hook(
        lambda _, entrees: decodes.append((modele.training, entrees[0])))
    return recus, decodes


def verifier_tirages(tirages):
    """Contrôler des bruits d'epsilon 0,02 sur des latents d'écart-type 0,5."""
    for i, tirage in enumerate(tirages):
        assert tirage.abs().min() > 0
        # Une valeur normale dépasse 6 écarts-types environ 2 fois sur un milliard.
        assert tirage.abs().max() < 6 * 0.02 * 0.5
        # L'ordre de grandeur suit celui des latents : au moins un quart d'epsilon.
        assert tirage.abs().max() > 0.02 * 0.5 / 4
        assert not any(torch.equal(tirage, autre) for autre in tirages[:i])


def test_bruit_selon_le_mode(noir_et_blanc):
    """10. train() bruite avant et après la dynamique, eval() coupe tout."""
    modele = creer_modele("sigmoid")
    modele._preparer_bruit({"bruit_latent": 0.02, "graine": 42})
    recus, decodes = observer_latents(modele)
    batch = next(noir_et_blanc.batchs_transitions(2))
    # L'encodeur recopie les deux pixels, la dynamique de poids nuls donne 0.
    propre = batch[0].flatten(1)
    modele.autoencodeur.fige = True
    modele.train()
    for _ in range(2):
        modele._perte(batch, nn.BCELoss())
        modele(*batch[:2])
    # Quatre passages, chacun avec un tirage avant et un après la dynamique.
    assert len(recus) == len(decodes) == 4
    verifier_tirages([latent - propre for _, latent in recus]
                     + [latent for _, latent in decodes])

    recus.clear()
    decodes.clear()
    modele.eval()
    modele._perte(batch, nn.BCELoss())
    modele(*batch[:2])
    assert len(recus) == len(decodes) == 2
    assert all(torch.equal(latent, propre) for _, latent in recus)
    assert all(torch.count_nonzero(latent) == 0 for _, latent in decodes)


@pytest.mark.parametrize("gel", [1, 0.9, 0])
def test_bruit_quel_que_soit_le_gel(noir_et_blanc, gel):
    """11. Un entraînement complet bruite les deux latents, même avec un AE figé."""
    modele = creer_modele("sigmoid")
    modele.autoencodeur.fige = True
    recus, decodes = observer_latents(modele)
    config = configuration(1, gel)
    config["entrainement"].update(bruit_latent=0.02)
    list(modele.entrainer(noir_et_blanc, noir_et_blanc, config))
    propre = noir_et_blanc.historiques.flatten(1)
    # Le bilan initial, en évaluation, précède la seule mise à jour.
    assert not recus[0][0] and torch.equal(recus[0][1], propre)
    recu, = [latent for entrainement, latent in recus if entrainement]
    # Si l'AE apprend aussi, le décodeur sert ensuite à la reconstruction.
    predit = [latent for entrainement, latent in decodes if entrainement][0]
    verifier_tirages([recu - propre, predit])


def test_bruit_ae_seul(noir_et_blanc):
    """12. L'AE appris seul décode un latent bruité, mais pas en évaluation."""
    ae = creer_modele("sigmoid").autoencodeur
    ae._preparer_bruit({"bruit_latent": 0.02, "graine": 42})
    decodes = []
    ae.decodeur.register_forward_pre_hook(
        lambda _, entrees: decodes.append(entrees[0]))
    historiques = next(noir_et_blanc.batchs_historiques(2))
    ae.train()._perte((historiques,), nn.BCELoss())
    ae.eval()._perte((historiques,), nn.BCELoss())
    verifier_tirages([decodes[0] - historiques.flatten(1)])
    assert torch.equal(decodes[1], historiques.flatten(1))


@pytest.mark.parametrize("forme", [(6, 2), (3, 2, 2)], ids=["conjoint", "separe"])
def test_bruit_a_l_echelle_des_latents(forme):
    """13. Une coordonnée 10 fois plus étalée reçoit un bruit 10 fois plus grand."""
    latents = torch.arange(12.).reshape(forme)

    def bruit(valeurs):
        """Repartir de la même graine pour comparer deux jeux de latents."""
        modele = creer_modele("sigmoid").train()
        modele._preparer_bruit(
            {"bruit_latent": 0.02, "graine": 42, "echelle_bruit": "coordonnee"})
        return modele._bruiter(valeurs) - valeurs

    bruits = [bruit(latents), bruit(latents * torch.tensor([1., 10.]))]
    # Même graine, même tirage : seule la seconde coordonnée change d'échelle.
    torch.testing.assert_close(bruits[1][..., 0], bruits[0][..., 0])
    torch.testing.assert_close(bruits[1][..., 1], 10 * bruits[0][..., 1],
                               rtol=1e-3, atol=1e-4)
    # L'écart-type porte sur tout le batch, pas sur chaque historique.
    torch.testing.assert_close(bruits[0].reshape(6, 2), bruit(latents.reshape(6, 2)))


def test_bruit_a_l_echelle_commune():
    """13 bis. Par défaut, le bruit a la même échelle dans toutes les directions."""
    # Écarts-types de 3 et 1, donc une variance moyenne de (9 + 1) / 2 = 5.
    latents = torch.tensor([[0., 0.], [6., 2.]])
    modele = creer_modele("sigmoid").train()
    modele._preparer_bruit({"bruit_latent": 0.02, "graine": 42})
    tirage = torch.randn(2, 2, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(
        modele._bruiter(latents) - latents, 0.02 * 5 ** 0.5 * tirage,
        rtol=1e-3, atol=1e-6)


def test_gradient_de_l_echelle():
    """14. Le gradient tient compte du bruit supplémentaire de latents agrandis."""
    modele = creer_modele("sigmoid").train()
    modele._preparer_bruit({"bruit_latent": 0.5, "graine": 42})
    latents = torch.tensor([[0., 0.], [1., 1.]], requires_grad=True)
    modele._bruiter(latents).sum().backward()
    # Un écart-type traité comme une constante donnerait exactement 1 partout.
    assert (latents.grad - 1).abs().min() > 1e-3


def test_metrique_sans_bruit(noir_et_blanc):
    """15. Couper le bruit pendant la mesure, puis reprendre l'entraînement."""
    modele = creer_modele("sigmoid")
    historiques, commandes, _ = next(noir_et_blanc.batchs_transitions(2))
    modes = []
    modele.dynamique.register_forward_pre_hook(
        lambda *_: modes.append(modele.training))

    def metrique(modele, _):
        """Comparer deux prédictions, différentes si le bruit était actif."""
        premiere, seconde = (modele(historiques, commandes) for _ in range(2))
        return float(torch.equal(premiere, seconde))

    config = configuration(2, 0)
    config["entrainement"].update(bruit_latent=0.5)
    bilans = [bilan for _, bilan in modele.entrainer(
        noir_et_blanc, noir_et_blanc, config, metrique=metrique)]
    assert [bilan["score"] for bilan in bilans] == [1, 1, 1]
    # Un seul batch par époque, toujours traité en mode entraînement.
    assert modes.count(True) == 2
