"""Vérifier la réutilisation des archives créées avant la francisation."""

import json
from dataclasses import replace

import numpy as np
import torch

from scripts.preparer_dataset import preparer_dataset
from tests.environnements.pong.fabrique import fabriquer_jeu
from utils.dataset import DatasetEpisodes
from utils.enregistrement import charger


def test_relecture_ancienne_sans_images(tmp_path):
    """Rejouer deux pas à partir des anciens noms de réglages et de champs NPZ."""
    jeu = fabriquer_jeu()
    jeu.regles = replace(jeu.regles, max_pas_episode=2)
    commandes = [["z"], ["down"]]
    images = [jeu.rendre().numpy()]
    for touches in commandes:
        image, termine = jeu.avancer(touches)
        images.append(image.numpy())
    assert termine
    chemin = tmp_path / "ancien.npz"
    reglages = {
        "width": 64, "height": 48, "fps": 10, "scale": 10,
        "points_to_win": 3, "max_episode_steps": 2, "score_height": 6,
        "ball_size": 2, "paddle_width": 2, "paddle_height": 10, "paddle_margin": 2,
    }
    np.savez_compressed(
        chemin, version=1, game="pong", settings=json.dumps(reglages),
        seed=42, actions=json.dumps(commandes),
    )
    match = charger(chemin)
    assert match.commandes == commandes
    np.testing.assert_array_equal(match.rendre(), np.stack(images), strict=True)


def test_ancien_dataset(tmp_path):
    """Retrouver l'historique répété, la commande et la cible d'un ancien dataset."""
    collecte = tmp_path / "collecte"
    collecte.mkdir()
    dossier = tmp_path / "dataset"
    (dossier / "actions").mkdir(parents=True)
    images = np.array([0, 1], dtype=np.uint8).reshape(2, 1, 1, 1)
    np.savez_compressed(
        collecte / "1.npz", version=1, game="demo", settings="{}", seed=17,
        actions='[["z"]]', frames=images,
    )
    np.savez_compressed(dossier / "actions" / "1.npz", actions=np.array([[True]]))
    metadonnees = {
        "version": 1, "collection": "../collecte", "history_length": 2,
        "keys": ["z"], "frame_shape": [1, 1, 1], "pixel_min": 0, "pixel_max": 1,
        "splits": {"train": [{"file": "1.npz", "seed": 17, "transitions": 1}]},
    }
    (dossier / "splits.json").write_text(json.dumps(metadonnees), encoding="utf-8")
    dataset = DatasetEpisodes(dossier, "entrainement")
    historique, commande, cible = dataset[0]
    torch.testing.assert_close(historique, torch.zeros((2, 1, 1, 1)))
    torch.testing.assert_close(commande, torch.ones((1,)))
    torch.testing.assert_close(cible, torch.ones((1, 1, 1)))


def test_preparation_ancienne_collecte(tmp_path):
    """Préparer un nouveau dataset depuis un manifeste et un épisode anglais."""
    chemin_config = tmp_path / "pipeline.toml"
    chemin_config.write_text(
        '[experiment]\ngame = "pong"\nseed = 42\ndata_dir = "data"\n'
        'results_dir = "results"\n[dynamics]\nhistory_length = 2\n'
        '[dataset]\ntrain_fraction = 0.8\nvalidation_fraction = 0.1\n'
        'test_fraction = 0.1\n',
        encoding="utf-8",
    )
    collecte = tmp_path / "collecte"
    collecte.mkdir()
    jeu = fabriquer_jeu()
    initiale = jeu.rendre().numpy()
    image, _ = jeu.avancer(["z"])
    reglages = {
        "width": 64, "height": 48, "fps": 10, "scale": 10,
        "points_to_win": 3, "max_episode_steps": 3000, "score_height": 6,
        "ball_size": 2, "paddle_width": 2, "paddle_height": 10, "paddle_margin": 2,
    }
    np.savez_compressed(
        collecte / "1.npz", version=1, game="pong", settings=json.dumps(reglages),
        seed=42, actions='[["z"]]', frames=np.stack((initiale, image.numpy())),
    )
    manifeste = {"game": "pong", "episodes": [
        {"file": "1.npz", "seed": 42, "transitions": 1, "key_counts": {"z": 1}},
    ]}
    (collecte / "manifest.json").write_text(json.dumps(manifeste), encoding="utf-8")
    dossier = preparer_dataset(collecte, "essai", chemin_config)
    dataset = DatasetEpisodes(dossier, "entrainement")
    assert len(dataset) == 1
    assert (dossier / "partitions.json").is_file()
    with np.load(dossier / "commandes" / "1.npz") as archive:
        assert archive.files == ["commandes"]
    historique, commande, cible = dataset[0]
    torch.testing.assert_close(
        historique, torch.tensor(np.stack((initiale, initiale))).float()
    )
    actives = {
        touche for touche, active in zip(dataset.vocabulaire, commande) if active
    }
    assert actives == {"z"}
    torch.testing.assert_close(cible, image.float())
