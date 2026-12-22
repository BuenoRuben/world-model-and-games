"""Configurations temporaires partagées par les tests."""

import pytest

from utils import config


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

[autoencodeur]
architecture = "conv"
encodage = "separe"
dimension_latente = 16
optimizer = "adam"
loss = "binary_cross_entropy"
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
    return config.charger_config(chemin_config)
