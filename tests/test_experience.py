"""Vérifier les archives sans dépendre de l'installation locale de Git."""

import json
from datetime import datetime, timedelta
from unittest.mock import patch

from utils.experience import dossier_nomme, demarrer_experience


def test_archivage(chemin_config):
    with patch("utils.experience.subprocess.check_output", return_value="abc123\n"):
        config, dossier = demarrer_experience(chemin_config)
    assert dossier.parent == chemin_config.parent / "runs"
    assert (dossier / "pipeline.toml").read_bytes() == chemin_config.read_bytes()
    metadonnees = json.loads((dossier / "metadonnees.json").read_text())
    assert metadonnees["graine"] == config["experience"]["graine"] == 17
    assert metadonnees["commit_git"] == "abc123"
    assert datetime.fromisoformat(metadonnees["debut_utc"]).utcoffset() == timedelta(0)


def test_lancements_distincts(chemin_config):
    _, premier = demarrer_experience(chemin_config)
    original = chemin_config.read_bytes()
    chemin_config.write_bytes(original.replace(b"17", b"18"))
    _, deuxieme = demarrer_experience(chemin_config)
    assert premier != deuxieme
    assert (premier / "pipeline.toml").read_bytes() == original
    assert (deuxieme / "pipeline.toml").read_bytes() == chemin_config.read_bytes()


def test_git_absent(chemin_config):
    with patch(
        "utils.experience.subprocess.check_output", side_effect=FileNotFoundError
    ):
        _, dossier = demarrer_experience(chemin_config)
    assert json.loads((dossier / "metadonnees.json").read_text())["commit_git"] is None


def test_dossiers_nommes(tmp_path):
    """Réserver des dossiers successifs sans écraser un premier résultat."""
    premier = dossier_nomme(tmp_path, "essai")
    (premier / "marker.txt").write_text("premier")
    deuxieme = dossier_nomme(tmp_path, "essai")
    troisieme = dossier_nomme(tmp_path, "essai")
    assert [premier.name, deuxieme.name, troisieme.name] == [
        "essai", "essai-1", "essai-2"
    ]
    assert (premier / "marker.txt").read_text() == "premier"


def test_dossiers_nommes_associes(tmp_path):
    """Éviter une collision dans les résultats même si les données sont libres."""
    donnees, resultats = tmp_path / "donnees", tmp_path / "resultats"
    (resultats / "essai").mkdir(parents=True)
    (resultats / "essai" / "marker.txt").write_text("ancien")
    lancement = dossier_nomme(resultats, "essai", racine_associee=donnees)
    assert lancement == resultats / "essai-1"
    assert (donnees / lancement.name).is_dir()
    assert (resultats / "essai" / "marker.txt").read_text() == "ancien"


def test_noms_dossiers_par_defaut(tmp_path):
    """Utiliser la minute courante et un suffixe en cas de collision."""
    with patch("utils.experience.datetime") as horloge:
        horloge.now.return_value = datetime(2026, 12, 22, 9, 30, 45)
        premier = dossier_nomme(tmp_path)
        deuxieme = dossier_nomme(tmp_path)
    assert premier.name == "20261222_0930"
    assert deuxieme.name == "20261222_0930-1"
