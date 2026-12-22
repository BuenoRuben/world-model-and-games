"""Vérifier les fins de match et le décompte des contacts de Pong."""

import tomllib
from pathlib import Path

import pytest

from environnements.pong.controleur import Parametres
from environnements.pong.diagnostics import Diagnostics
from environnements.pong.physique import Balle
from scripts.collecter import resumer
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
