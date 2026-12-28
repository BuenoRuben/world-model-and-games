"""Vérifier le parcours complet depuis le TOML jusqu'aux résultats sur disque."""

import csv
import json
from unittest.mock import patch

import numpy as np

from models.autoencoders import AutoencodeurConvolutif
from models.base import Modele
from scripts.entrainer import entrainer


def espionner_evaluation(effet=Modele.evaluer):
    """Observer les évaluations de l'AE en exécutant le vrai calcul."""
    return patch.object(AutoencodeurConvolutif, "evaluer", autospec=True,
                        side_effect=effet)


def test_partition_test_vide_ignoree_par_defaut(experience_ae):
    """Une ouverture du test vide ferait échouer le lanceur."""
    sortie = entrainer(experience_ae()).autoencodeur
    assert not (sortie / "test.json").exists()


def test_evaluation_finale_unique_apres_validation(experience_ae, capsys):
    """Réserver les mesures sur le test aux meilleurs poids."""
    chemin = experience_ae(test_final=True)
    with espionner_evaluation() as mesure:
        sortie = entrainer(chemin, test_final=True).autoencodeur
    tests = [a for a in mesure.call_args_list if a.args[1].episodes[0]["graine"] == 3]
    assert len(tests) == 1
    journal = capsys.readouterr().out
    assert journal.rindex("Validation") < journal.index("Test modele")
    bilan = json.loads((sortie / "test.json").read_text(encoding="utf-8"))
    assert set(bilan) == {"modele", "noir", "copie"}
    for valeurs in bilan.values():
        assert set(valeurs) == {"bce", "mae", "mse"}


def test_archivage_deux_epochs_puis_dynamique(experience_ae, capsys):
    """Conserver la configuration et le bilan initial avant les deux epochs."""
    chemin = experience_ae(epochs=2)
    sortie = entrainer(chemin).autoencodeur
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
    assert "--- dynamique" in capsys.readouterr().out


def test_conjoint_longueur_du_dataset(experience_ae):
    """Entraîner sur les quatre images archivées malgré un TOML passé à deux."""
    chemin = experience_ae(epochs=1)
    texte = chemin.read_text(encoding="utf-8").replace('"separe"', '"conjoint"')
    chemin.write_text(
        texte.replace("[dataset]", "[dataset]\nlongueur_historique = 2"),
        encoding="utf-8",
    )
    sortie = entrainer(chemin).autoencodeur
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
