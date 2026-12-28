"""Vérifier les fins de match et le décompte des contacts de Pong."""

import json
import tomllib
from pathlib import Path

import pytest

from environments.pong.controleur import Parametres
from environments.pong.diagnostics import Diagnostics
from environments.pong.physique import Balle
from scripts.collecter import collecter, resumer
from utils.collecte import collecter_episodes
from utils.enregistrement import charger


def test_trois_matchs_limite_pas(tmp_path):
    """Conserver les trois matchs à 0–0 et compter quinze transitions."""
    with Path(__file__).with_name("config.toml").open("rb") as fichier:
        config = tomllib.load(fichier)
    config["experience"].update(jeu="pong", dossier_donnees=str(tmp_path))
    config["collecte"] = {"episodes": 3}
    config["jeux"]["pong"]["max_pas_episode"] = 5
    lignes = list(collecter_episodes(config, tmp_path, Parametres()))
    fichiers = sorted(tmp_path.glob("*.npz"))
    assert [chemin.name for chemin in fichiers] == [
        "000001.npz", "000002.npz", "000003.npz"
    ]
    for chemin in fichiers:
        match = charger(chemin)
        assert len(match.commandes) == 5
        assert len(match.images) == 6
    bilan = resumer(lignes, secondes=1)
    assert bilan["transitions"] == 15
    assert bilan["diagnostics"]["limite_atteinte"] == 3


@pytest.mark.parametrize("y, score, contacts", [
    (25, [0, 0], 1),
    (19, [0, 1], 0),
], ids=["contact_raquette", "nouveau_service"])
def test_inversion_horizontale(jeu, y, score, contacts):
    """Distinguer rebond et nouveau service malgré la même inversion horizontale."""
    # La raquette commence à 22. Après le pas, la balle couvre 26–27 ou 20–21.
    jeu.balle = Balle(x=4, y=y, dx=-1, dy=1)
    diagnostics = Diagnostics(jeu)
    jeu.avancer([])
    diagnostics.observer(jeu)
    assert jeu.scores == score
    assert jeu.balle.dx == 1
    assert diagnostics.contacts == contacts


@pytest.fixture
def config_collecte(tmp_path):
    """Préparer une petite collecte avec la part de parties parfaites demandée."""
    def ecrire(fraction):
        reference = Path(__file__).with_name("config.toml")
        reglages = reference.read_text(encoding="utf-8").replace(
            "[experience]",
            '[experience]\njeu = "pong"\n'
            'dossier_donnees = "data"\ndossier_resultats = "results"',
        ).replace("max_pas_episode = 3000", "max_pas_episode = 600")
        chemin = tmp_path / "pipeline.toml"
        chemin.write_text(reglages + f"""
[collecte]
episodes = 3
[collecte.pong]
fraction_parties_parfaites = {fraction}
[dataset]
fraction_entrainement = 0.8
fraction_validation = 0.1
fraction_test = 0.1
""", encoding="utf-8")
        return chemin

    return ecrire


def test_reglage_du_toml(config_collecte, tmp_path):
    """5. Appliquer et archiver la part de parties parfaites demandée."""
    dossier = collecter(config_collecte(1.0))
    fichiers = list(dossier.glob("*.npz"))
    assert len(fichiers) == 3
    for fichier in fichiers:
        images = charger(fichier).images
        assert len(images) == 601
        # Les six premières lignes contiennent le score.
        assert not images[:, :, :6].any()
    archive = tmp_path / "results" / dossier.name / "collecte.json"
    parametres = json.loads(archive.read_text(encoding="utf-8"))
    assert parametres["fraction_parties_parfaites"] == 1


def test_fraction_impossible(config_collecte, tmp_path):
    """6. Refuser 150 % avant de jouer le moindre match."""
    with pytest.raises(ValueError, match="entre 0 et 1"):
        collecter(config_collecte(1.5))
    assert not list(tmp_path.rglob("*.npz"))
