"""Contrôler le fichier et la visionneuse sans simulateur installé pour ce jeu."""

from unittest.mock import patch

import numpy as np
import pygame
import pytest

from scripts.replay import replay
from utils.recording import Recording, load


@pytest.fixture
def match():
    """Trois images distinctes et deux commandes, dont une sans touche."""
    frames = np.array([[[[0, 0]]], [[[0, 1]]], [[[1, 0]]]], dtype=np.uint8)
    return Recording("demo", {}, 17, [["z", "x"], []], frames)


def test_round_trip(tmp_path, match):
    """Retrouver les pixels, le type et toutes les touches après compression."""
    restored = load(match.save(tmp_path))
    np.testing.assert_array_equal(restored.frames, match.frames, strict=True)
    assert restored.actions == [["z", "x"], []]
    assert restored.seed == 17


def test_missing_frame(match):
    """Refuser deux images pour deux commandes dès la création."""
    with pytest.raises(ValueError, match="T [+] 1"):
        Recording("demo", {}, 17, match.actions, match.frames[:2])


def test_replay_alignment(tmp_path, match, monkeypatch):
    """Avancer d'un pas et contrôler les paires et les touches affichées."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    right = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT)
    close = pygame.event.Event(pygame.QUIT)
    with (
        patch.object(pygame.event, "get", side_effect=[[right], [close]]),
        patch.object(pygame.display, "set_caption") as caption,
        patch("scripts.replay.render") as draw,
    ):
        replay(match.save(tmp_path))
    # Les deux images de largeur 2 sont séparées par une colonne blanche.
    first, second = draw.call_args_list
    np.testing.assert_array_equal(first.args[1], [[[0, 0, 1, 0, 1]]])
    np.testing.assert_array_equal(second.args[1], [[[0, 1, 1, 1, 0]]])
    assert "z + x" in caption.call_args_list[0].args[0]
    assert "aucune touche" in caption.call_args_list[1].args[0]
