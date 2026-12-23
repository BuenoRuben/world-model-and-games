"""Vérifier le parcours complet depuis le TOML jusqu'aux résultats sur disque."""

import csv
import json
from unittest.mock import patch

import numpy as np
import pytest

from scripts.entrainer import entrainer
from utils.enregistrement import Enregistrement
from utils.evaluer_autoencodeur import evaluer_autoencodeur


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
            episode = dict(fichier=fichier.name, graine=graine, transitions=1)
            partitions[nom].append(episode)
        meta = dict(version=2, collecte="../../../collecte", jeu="demo",
                    longueur_historique=4, touches=[], forme_image=[1, 8, 8],
                    pixel_min=0, pixel_max=1, partitions=partitions)
        (dossier / "partitions.json").write_text(json.dumps(meta), encoding="utf-8")
        return chemin_config

    return preparer


def test_partition_test_vide_ignoree_par_defaut(experience_ae):
    """Une ouverture du test vide ferait échouer le lanceur."""
    sortie = entrainer(experience_ae())
    assert not (sortie / "test.json").exists()


def test_evaluation_finale_unique_apres_validation(experience_ae, capsys):
    """Réserver les mesures sur le test aux derniers poids."""
    chemin = experience_ae(test_final=True)
    cible = "scripts.entrainer.evaluer_autoencodeur"
    with patch(cible, wraps=evaluer_autoencodeur) as mesure:
        sortie = entrainer(chemin, test_final=True)
    mesure.assert_called_once()
    assert mesure.call_args.args[1].episodes[0]["graine"] == 3
    journal = capsys.readouterr().out
    assert journal.rindex("Validation") < journal.index("Test modele")
    bilan = json.loads((sortie / "test.json").read_text(encoding="utf-8"))
    assert set(bilan) == {"modele", "noir", "copie"}
    for valeurs in bilan.values():
        assert set(valeurs) == {"bce", "mae", "mse"}


def test_archivage_deux_epochs_et_avertissement_dynamique(experience_ae, capsys):
    """Conserver la configuration et le bilan initial avant les deux epochs."""
    chemin = experience_ae(epochs=2)
    sortie = entrainer(chemin)
    assert (sortie / "pipeline.toml").read_bytes() == chemin.read_bytes()
    meta = json.loads((sortie / "metadonnees.json").read_text(encoding="utf-8"))
    assert meta["dataset"] == "mon_dataset"
    assert meta["graine_entrainement"] == 42
    assert meta["device"] == "cpu"
    with (sortie / "metriques.csv").open(encoding="utf-8", newline="") as fichier:
        lignes = list(csv.DictReader(fichier))
    assert [ligne["epoch"] for ligne in lignes] == ["0", "1", "2"]
    assert lignes[0]["train_loss"] == ""
    assert all(float(ligne["train_loss"]) >= 0 for ligne in lignes[1:])
    references = sortie / "references_validation.json"
    assert set(json.loads(references.read_text(encoding="utf-8"))) == {"noir", "copie"}
    assert "modèle de dynamique non implémenté (#6)" in capsys.readouterr().out


def test_conjoint_longueur_du_dataset(experience_ae):
    """Entraîner sur les quatre images archivées malgré un TOML passé à deux."""
    chemin = experience_ae(epochs=1)
    texte = chemin.read_text(encoding="utf-8").replace('"separe"', '"conjoint"')
    chemin.write_text(
        texte.replace("[dataset]", "[dataset]\nlongueur_historique = 2"),
        encoding="utf-8",
    )
    sortie = entrainer(chemin)
    meta = json.loads((sortie / "metadonnees.json").read_text(encoding="utf-8"))
    assert meta["longueur_historique"] == 4
    assert meta["device"] == "cpu"
    with (sortie / "metriques.csv").open(encoding="utf-8", newline="") as fichier:
        lignes = list(csv.DictReader(fichier))
    assert [ligne["epoch"] for ligne in lignes] == ["0", "1"]
    assert np.isfinite(float(lignes[1]["train_loss"]))
    for ligne in lignes:
        for mesure in ("val_bce", "val_mse", "val_mae"):
            assert np.isfinite(float(ligne[mesure]))
