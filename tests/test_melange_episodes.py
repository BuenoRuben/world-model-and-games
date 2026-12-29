"""Vérifier les batchs quand plusieurs parties sont mélangées ensemble."""

import json

import numpy as np
import pytest

from utils.dataset import DatasetEpisodes
from utils.enregistrement import Enregistrement

PAS = 4


@pytest.fixture
def lire(tmp_path):
    """Créer des images d'un pixel : numéro de partie × 10 + numéro d'image.

    Les parties 1 à 3 servent à l'entraînement, 4 et 5 à la validation, 6 et 7
    au test. Les deux touches écrivent le numéro du pas en binaire.
    """
    partitions = {"entrainement": [1, 2, 3], "validation": [4, 5], "test": [6, 7]}
    (tmp_path / "dataset/commandes").mkdir(parents=True)
    commandes = np.array([[pas & 1, pas >> 1] for pas in range(PAS)], dtype=np.bool_)
    lignes = {}
    for partition, parties in partitions.items():
        lignes[partition] = []
        for partie in parties:
            images = 10 * partie + np.arange(PAS + 1, dtype=np.uint8)
            Enregistrement(
                "demo", {}, partie, [[]] * PAS, images.reshape(-1, 1, 1, 1)
            ).sauvegarder(tmp_path / "collecte", nom_fichier=f"{partie}.npz")
            np.savez_compressed(tmp_path / f"dataset/commandes/{partie}.npz",
                                commandes=commandes)
            lignes[partition].append(
                dict(fichier=f"{partie}.npz", graine=partie, transitions=PAS))
    (tmp_path / "dataset/partitions.json").write_text(json.dumps(dict(
        version=2, collecte="../collecte", touches=["un", "deux"], pixel_min=0,
        pixel_max=255, longueur_historique=2, forme_image=[1, 1, 1],
        partitions=lignes,
    )), encoding="utf-8")

    def lire(melanges, partition="entrainement"):
        """Renvoyer, par batch, les tuples (avant, courante, pas, suivante)."""
        dataset = DatasetEpisodes(tmp_path / "dataset", partition, melanges)
        batchs = []
        for batch in dataset.batchs_transitions(4, np.random.default_rng(42)):
            historiques, touches, cibles = (t.flatten(1).numpy() for t in batch)
            pixels = np.rint(255 * np.hstack((historiques, cibles))).astype(int)
            pas = touches @ [1, 2]
            batchs.append([(avant, courante, int(p), suivante) for
                           (avant, courante, suivante), p in zip(pixels.tolist(), pas)])
        return batchs

    return lire


def parties(batch):
    """Lire le numéro de partie dans les dizaines de l'image courante."""
    return {courante // 10 for _, courante, _, _ in batch}


def test_une_seule_partie(lire):
    """1. Avec K = 1, chaque batch de 4 contient les 4 pas d'une partie."""
    batchs = lire(1)
    assert sorted(sorted(parties(batch)) for batch in batchs) == [[1], [2], [3]]


@pytest.mark.parametrize("melanges", [2, 10])
def test_plusieurs_parties(lire, melanges):
    """2. Mélanger les parties sans perdre ni répéter une transition."""
    batchs = lire(melanges)
    courantes = [courante for batch in batchs for _, courante, _, _ in batch]
    # Images 0 à 3 de chaque partie : la quatrième transition mène à l'image 4.
    assert sorted(courantes) == [10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]
    assert any(len(parties(batch)) > 1 for batch in batchs)


def test_partitions_separees(lire):
    """3. Même en chargeant tout, ne lire que les parties d'entraînement."""
    assert set().union(*map(parties, lire(10))) == {1, 2, 3}
    assert set().union(*map(parties, lire(10, "validation"))) == {4, 5}


def test_transitions_dans_leur_partie(lire):
    """4. Garder ensemble l'historique, la touche et l'image suivante."""
    for batch in lire(10):
        for avant, courante, pas, suivante in batch:
            assert courante % 10 == pas
            assert suivante == courante + 1
            # Au premier pas, l'image initiale est répétée.
            assert avant == (courante if pas == 0 else courante - 1)
