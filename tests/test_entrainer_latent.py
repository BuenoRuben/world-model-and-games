"""Vérifier l'entraînement sur plusieurs pas enchaînés dans le latent."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from tests.test_deroulement import creer_modele
from utils.dataset import DatasetEpisodes
from utils.enregistrement import Enregistrement
from utils.losses import lire_losses


@pytest.fixture
def dataset(tmp_path):
    """Écrire une partie de 6 pas et une de 3, avec des images d'un pixel.

    Une image vaut 10 × numéro de partie + numéro de l'image. Les trois touches
    écrivent le numéro du pas en binaire.
    """
    (tmp_path / "dataset/commandes").mkdir(parents=True)
    lignes = []
    for partie, pas in ((1, 6), (2, 3)):
        images = 10 * partie + np.arange(pas + 1, dtype=np.uint8)
        Enregistrement(
            "demo", {}, partie, [[]] * pas, images.reshape(-1, 1, 1, 1)
        ).sauvegarder(tmp_path / "collecte", nom_fichier=f"{partie}.npz")
        np.savez_compressed(
            tmp_path / f"dataset/commandes/{partie}.npz",
            commandes=np.array([[p & 1, p >> 1 & 1, p >> 2] for p in range(pas)],
                               dtype=np.bool_),
        )
        lignes.append(dict(fichier=f"{partie}.npz", graine=partie, transitions=pas))
    (tmp_path / "dataset/partitions.json").write_text(json.dumps(dict(
        version=2, collecte="../collecte", touches=["a", "b", "c"], pixel_min=0,
        pixel_max=255, longueur_historique=1, forme_image=[1, 1, 1],
        partitions={"entrainement": lignes},
    )), encoding="utf-8")
    return DatasetEpisodes(tmp_path / "dataset", "entrainement")


def lire(batch):
    """Traduire un batch en listes : image de départ, pas joués, images suivantes."""
    historiques, touches, cibles = batch
    return [
        (round(255 * depart.item()), (suite @ torch.tensor([1., 2., 4.])).tolist(),
         [round(255 * image) for image in images.flatten().tolist()])
        for depart, suite, images in zip(historiques, touches, cibles)
    ]


def test_sequences_dans_leur_partie(dataset):
    """1. Partir des pas suivis de 3 images, sans passer à l'autre partie."""
    rng = np.random.default_rng(42)
    batchs = dataset.batchs_sequences(2, 3, rng)
    sequences = [sequence for batch in batchs for sequence in lire(batch)]
    assert sorted(sequences) == [
        (10, [0, 1, 2], [11, 12, 13]), (11, [1, 2, 3], [12, 13, 14]),
        (12, [2, 3, 4], [13, 14, 15]), (13, [3, 4, 5], [14, 15, 16]),
        (20, [0, 1, 2], [21, 22, 23]),
    ]


@pytest.mark.parametrize("longueur, attendu", [
    (3, {1: (4, 3), 2: (1, 3)}), (-1, {1: (1, 6), 2: (1, 3)}),
], ids=["trois_pas", "partie_entiere"])
def test_une_partie_par_batch(dataset, longueur, attendu):
    """2. Avec batch_size = -1, grouper les départs de chaque partie."""
    formes = {}
    for batch in dataset.batchs_sequences(-1, longueur, np.random.default_rng(42)):
        partie, = {depart // 10 for depart, _, _ in lire(batch)}
        # Nombre de départs, puis nombre de pas de chaque séquence.
        formes[partie] = tuple(batch[2].shape[:2])
    assert formes == attendu
    assert dataset.compter_batchs(-1, longueur) == 2


def preparer(modele, *, reconstruction=0, fenetre=False):
    """Choisir une MSE, simple à calculer à la main, et rester dans le latent."""
    modele._pas_latents = -1
    modele._losses = lire_losses({"losses": {
        "prediction": {"fonction": "mse", "fenetre": fenetre},
        "reconstruction": {"fonction": "mse", "lambda": reconstruction},
    }})
    return modele


def sequence(depart, suite):
    """Former un batch d'une seule séquence d'images d'un pixel, sans touche."""
    return (torch.tensor(depart).reshape(1, -1, 1, 1, 1), torch.zeros(1, len(suite), 1),
            torch.tensor(suite).reshape(1, -1, 1, 1, 1))


def test_repartir_de_ses_latents():
    """3. Une dynamique qui ajoute 0,1 reçoit 0, puis 0,1, puis 0,2."""
    modele = preparer(creer_modele([[1., 0.]], [0.1]))
    recus = []
    modele.dynamique.register_forward_pre_hook(
        lambda _, entrees: recus.append(entrees[0].item()))
    # Les vraies images sont loin des prédictions : elles ne doivent pas servir.
    modele._perte(sequence([0.], [0.7, 0.8, 0.9]), nn.MSELoss())
    assert recus == pytest.approx([0, 0.1, 0.2])


def test_moyenne_des_pas():
    """4. Prédire 0,1, 0,2 et 0,3 donne des écarts de 0,1, 0,2 et 0."""
    modele = preparer(creer_modele([[1., 0.]], [0.1]))
    total, suivies, _ = modele._perte(sequence([0.], [0., 0.4, 0.3]), nn.MSELoss())
    attendu = (0.1 ** 2 + 0.2 ** 2 + 0) / 3
    assert suivies["train_loss"].item() == pytest.approx(attendu)
    assert total.item() == pytest.approx(attendu)


def test_gradient_a_travers_les_pas():
    """5. Une erreur au dernier pas corrige aussi l'image de départ encodée."""
    modele = preparer(creer_modele([[1., 0.]], [0.1]))
    # Seule la troisième prédiction est fausse : 0,3 au lieu de 0,5.
    modele._perte(sequence([0.], [0.1, 0.2, 0.5]), nn.MSELoss())[0].backward()
    # L'encodeur n'agit que sur le départ. Dérivée de (z + 0,3 - 0,5)² / 3 en z = 0.
    gradient = modele.autoencodeur.encodeur[-2].bias.grad.item()
    assert gradient == pytest.approx(2 * (0.3 - 0.5) / 3)


@pytest.mark.parametrize("fenetre, attendu", [(False, 0), (True, 0.9 ** 2 / 2)])
def test_fenetre_entiere(fenetre, attendu):
    """6. Noter ou ignorer l'image ancienne redonnée par le latent prédit."""
    # Le latent prédit redonne toujours 0,9 puis 0,3. La vraie fenêtre est 0 puis 0,3.
    modele = preparer(creer_modele([[0., 0., 0.]] * 2, [0.9, 0.3], longueur=2),
                      fenetre=fenetre)
    _, suivies, _ = modele._perte(sequence([0., 0.], [0.3]), nn.MSELoss())
    assert suivies["train_loss"].item() == pytest.approx(attendu)


def test_bruit_avec_une_seule_partie():
    """7. Mesurer l'écart-type du bruit sur toutes les images de la partie."""
    modele = preparer(creer_modele([[0., 0.]], [0.])).train()
    modele._preparer_bruit({"bruit_latent": 0.02, "graine": 42})
    recus = []
    modele.dynamique.register_forward_pre_hook(
        lambda _, entrees: recus.append(entrees[0].abs().item()))
    # Départs 0, 1, 0, 1, 0, 1 : écart-type de 0,5. La dynamique prédit toujours 0,
    # donc tout ce qu'elle reçoit est du bruit.
    modele._perte(sequence([0.], [1., 0., 1., 0., 1., 0.]), nn.MSELoss())
    assert len(recus) == 6
    assert min(recus) > 0
    assert 0.02 * 0.5 / 4 < max(recus) < 6 * 0.02 * 0.5
