"""Vérifier la capture du clavier jusqu'à la relecture du fichier."""

import tomllib
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import pygame
import pytest

from environnements.pong.jeu import Pong
from environnements.pong.jouer import jouer
from utils.enregistrement import Enregistreur, charger


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Utiliser une fenêtre virtuelle et isoler les fichiers de chaque match."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with Path(__file__).with_name("config.toml").open("rb") as fichier:
        config = tomllib.load(fichier)
    config["experience"].update(jeu="pong", dossier_donnees=str(tmp_path), graine=17)
    config["dynamique"]["longueur_historique"] = 4
    config["jeux"]["pong"].update(max_pas_episode=5, fps=100)
    return config


def test_enregistrement_touche_inconnue_maintenue(tmp_path, config):
    """Garder X à chaque pas sans enregistrer les copies de l'image initiale."""
    # Une seule pression, quatre pas sans événement, puis fermeture du jeu.
    pression = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_x)
    fermeture = pygame.event.Event(pygame.QUIT)
    evenements = [[pression], [], [], [], [], [fermeture]]
    with patch.object(pygame.event, "get", side_effect=evenements):
        jouer(config, enregistrer=True)

    chemin, = (tmp_path / "pong").glob("*.npz")
    match = charger(chemin)
    assert match.images.shape == (6, 1, 48, 64)
    assert match.commandes == [["x"]] * 5
    assert match.graine == 17


def test_match_interrompu(tmp_path, config):
    """Fermer après deux pas sur cinq sans laisser de fichier."""
    fermeture = pygame.event.Event(pygame.QUIT)
    with patch.object(pygame.event, "get", side_effect=[[], [], [fermeture]]):
        jouer(config, enregistrer=True)
    assert not list(tmp_path.rglob("*.npz"))


def test_relecture_reproductible_sans_images(config):
    """Comparer cinq images recalculées aux images du match de référence."""
    config["enregistrement"] = {"sauvegarder_images": False}
    config["jeux"]["pong"]["max_pas_episode"] = 50
    jeu = Pong(config)
    generateur = Random(123)
    enregistreur = Enregistreur(config, jeu.rendre().numpy())
    attendu = {}
    commandes = []
    for pas in range(1, 51):
        touches = [touche for touche in ("z", "s", "up", "down", "x")
                   if generateur.randrange(2)]
        commandes.append(touches)
        image, termine = jeu.avancer(touches)
        enregistreur.ajouter(touches, image.numpy())
        assert termine == (pas == 50)
        if pas in (10, 20, 30, 40, 50):
            attendu[pas] = image.numpy().copy()

    assert enregistreur.images is None
    chemin = enregistreur.sauvegarder()
    with np.load(chemin) as archive:
        assert "images" not in archive.files
    match = charger(chemin)
    assert match.images is None
    assert match.graine == 17
    assert match.commandes == commandes
    images = match.rendre()
    assert len(images) == 51
    for pas, image in attendu.items():
        np.testing.assert_array_equal(images[pas], image, strict=True)
