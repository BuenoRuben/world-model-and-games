"""Vérifier la capture du clavier jusqu'à la relecture du fichier."""

import tomllib
from pathlib import Path
from unittest.mock import patch

import pygame
import pytest

from environments.pong.play import play
from utils.recording import load


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Utiliser une fenêtre virtuelle et isoler les fichiers de chaque match."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with Path(__file__).with_name("config.toml").open("rb") as file:
        config = tomllib.load(file)
    config["experiment"].update(game="pong", data_dir=str(tmp_path), seed=17)
    config["dynamics"]["history_length"] = 4
    config["games"]["pong"].update(max_episode_steps=5, fps=100)
    return config


def test_record_held_unknown_key(tmp_path, config):
    """Garder X à chaque pas sans enregistrer les copies de l'image initiale."""
    # Une seule pression, quatre pas sans événement, puis fermeture du jeu.
    press = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_x)
    close = pygame.event.Event(pygame.QUIT)
    events = [[press], [], [], [], [], [close]]
    with patch.object(pygame.event, "get", side_effect=events):
        play(config, record=True)

    path, = (tmp_path / "pong").glob("*.npz")
    match = load(path)
    assert match.frames.shape == (6, 1, 48, 64)
    assert match.actions == [["x"]] * 5
    assert match.seed == 17


def test_interrupted_match(tmp_path, config):
    """Fermer après deux pas sur cinq sans laisser de fichier."""
    close = pygame.event.Event(pygame.QUIT)
    with patch.object(pygame.event, "get", side_effect=[[], [], [close]]):
        play(config, record=True)
    assert not list(tmp_path.rglob("*.npz"))
