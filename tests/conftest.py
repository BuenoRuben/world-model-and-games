"""Configurations temporaires partagées par les tests."""

import json

import numpy as np
import pytest

from utils import config
from utils.enregistrement import Enregistrement


@pytest.fixture
def chemin_config(tmp_path, monkeypatch):
    """Créer un jeu sans paramètres et isoler tous les résultats du projet."""
    environnements = tmp_path / "environments"
    (environnements / "demo").mkdir(parents=True)
    monkeypatch.setattr(config, "ENVIRONNEMENTS", environnements)
    chemin = tmp_path / "params.toml"
    chemin.write_text(
        """[experience]
jeu = "demo"
graine = 17
dossier_resultats = "runs"
dossier_donnees = "data"
[dynamique]
longueur_historique = 4
[dataset]
fraction_entrainement = 0.8
fraction_validation = 0.1
fraction_test = 0.1
""",
        encoding="utf-8",
    )
    return chemin


@pytest.fixture
def config_ae(chemin_config):
    """Isoler le lancement CPU et son petit AE du TOML et des données personnelles."""
    with chemin_config.open("a", encoding="utf-8") as fichier:
        fichier.write("""
[entrainement]
dataset = "mon_dataset"
graine = 42
device = "cpu"
loss = "binary_cross_entropy"

[autoencodeur]
architecture = "conv"
encodage = "separe"
dimension_latente = 16
optimizer = "adam"
learning_rate = 0.01
batch_size = 3
epochs = 2

[autoencodeur.encodeur]
canaux = [4]
kernel_size = [2]
stride = [2]
padding = [0]
activation = ["relu"]

[autoencodeur.decodeur]
canaux = ["auto"]
kernel_size = [2]
stride = [2]
padding = [0]
activation = ["sigmoid"]
""")
    texte = chemin_config.read_text(encoding="utf-8")
    texte = texte.replace("[dynamique]\n", """[dynamique]
architecture = "mlp"
optimizer = "adam"
learning_rate = 0.01
batch_size = 3
epochs = 1
""")
    chemin_config.write_text(texte + """
[dynamique.mlp]
dimensions_cachees = [4]
activation = ["relu"]
""", encoding="utf-8")
    return config.charger_config(chemin_config)


@pytest.fixture
def experience_ae(config_ae, chemin_config, tmp_path):
    """Construire un match distinct par partition dans une collecte temporaire."""
    def preparer(*, test_final=False, epochs=1):
        texte = chemin_config.read_text(encoding="utf-8")
        chemin_config.write_text(texte.replace("epochs = 2", f"epochs = {epochs}"),
                                 encoding="utf-8")
        dossier = tmp_path / "data/demo/datasets/mon_dataset"
        dossier.mkdir(parents=True)
        partitions = {"entrainement": [], "validation": [], "test": []}
        for graine, nom in enumerate(partitions, 1):
            if nom == "test" and not test_final:
                continue
            images = np.zeros((2, 1, 8, 8), dtype=np.uint8)
            images[1, 0, graine] = 1
            match = Enregistrement("demo", {}, graine, [[]], images)
            fichier = match.sauvegarder(tmp_path / "data/collecte")
            (dossier / "commandes").mkdir(exist_ok=True)
            np.savez_compressed(dossier / "commandes" / fichier.name,
                                commandes=np.zeros((1, 1), dtype=np.bool_))
            episode = dict(fichier=fichier.name, graine=graine, transitions=1)
            partitions[nom].append(episode)
        meta = dict(version=2, collecte="../../../collecte", jeu="demo",
                    longueur_historique=4, touches=["z"], forme_image=[1, 8, 8],
                    pixel_min=0, pixel_max=1, partitions=partitions)
        (dossier / "partitions.json").write_text(json.dumps(meta), encoding="utf-8")
        return chemin_config

    return preparer
