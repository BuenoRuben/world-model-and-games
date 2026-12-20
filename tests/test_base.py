"""Vérifier l'historique initial sans dépendre d'un moteur de jeu."""

import pytest
import torch

from environments.base import BaseEnvironment


class DemoEnvironment(BaseEnvironment):
    """Afficher un seul pixel blanc pour distinguer l'image d'un fond vide."""

    recommended_history_length = 2
    pixel_min, pixel_max = 0, 1

    def __init__(self, history_length=2, shape=(1, 48, 64)):
        super().__init__(history_length)
        self.channels, self.height, self.width = shape

    def reset(self, seed=42):
        return self._initial_history()

    def render(self):
        image = torch.zeros(self.channels, self.height, self.width, dtype=torch.uint8)
        image[:, 0, 0] = 1
        return image

    def step(self, keys):
        raise AssertionError("Une initialisation ne doit pas avancer le jeu")

    def encode_inputs(self, keys):
        raise NotImplementedError


def test_configured_history_overrides_recommendation():
    game = DemoEnvironment(history_length=4)
    assert game.recommended_history_length == 2
    assert game.reset().shape[0] == 4


@pytest.mark.parametrize("shape", [(1, 48, 64), (3, 32, 32)])
def test_history_shape(shape):
    images = DemoEnvironment(shape=shape).reset()
    assert images.shape == (2, *shape)
    assert images.dtype == torch.uint8


def test_history_repeats_initial_frame():
    game = DemoEnvironment()
    assert all(torch.equal(image, game.render()) for image in game.reset())


def test_history_frames_are_independent():
    images = DemoEnvironment().reset()
    images[0, 0, 0, 0] = 0
    assert images[1, 0, 0, 0].item() == 1
