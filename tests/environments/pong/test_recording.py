"""Vérifier la capture du clavier jusqu'à la relecture du fichier."""

import tomllib
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import pygame
import pytest

from environments.pong.game import Pong
from environments.pong.play import play
from utils.recording import Recorder, load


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


def test_seeded_replay_without_frames(config):
    """Comparer cinq images recalculées aux images du match de référence."""
    config["recording"] = {"save_frames": False}
    config["games"]["pong"]["max_episode_steps"] = 50
    game = Pong(config)
    random = Random(123)
    recorder = Recorder(config, game.render().numpy())
    expected = {}
    actions = []
    for step in range(1, 51):
        keys = [key for key in ("z", "s", "up", "down", "x") if random.randrange(2)]
        actions.append(keys)
        frame, done = game.step(keys)
        recorder.append(keys, frame.numpy())
        assert done == (step == 50)
        if step in (10, 20, 30, 40, 50):
            expected[step] = frame.numpy().copy()

    assert recorder.frames is None
    path = recorder.save()
    with np.load(path) as archive:
        assert "frames" not in archive.files
    match = load(path)
    assert match.frames is None
    assert match.seed == 17
    assert match.actions == actions
    frames = match.render()
    assert len(frames) == 51
    for step, image in expected.items():
        np.testing.assert_array_equal(frames[step], image, strict=True)
