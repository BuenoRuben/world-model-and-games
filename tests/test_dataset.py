"""Vérifier les historiques et l'encodage sur des données de référence explicites."""

import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

from utils.dataset import EpisodeDataset, encode_actions, keyboard_vocabulary
from utils.recording import Recording, load


def test_keyboard_vocabulary():
    """Conserver les touches connues même absentes et une touche observée inconnue."""
    episodes = [{"key_counts": {"z": 3, "custom": 1}}]
    vocabulary = keyboard_vocabulary(episodes)
    assert {"z", "s", "up", "down", "escape", "custom"} <= set(vocabulary)
    assert vocabulary == sorted(set(vocabulary))


def test_encode_actions():
    """Distinguer les colonnes, les pressions simultanées et l'absence de touche."""
    result = encode_actions([["z", "x"], ["z", "s"], []], ["s", "x", "z"])
    expected = np.array([[0, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=np.bool_)
    np.testing.assert_array_equal(result, expected, strict=True)


@pytest.fixture
def prepare_reference(tmp_path):
    """Écrire deux épisodes de quatre pas, avec des pixels repérables."""
    collection = tmp_path / "collection"
    directory = tmp_path / "dataset"
    commands = directory / "actions"
    commands.mkdir(parents=True)
    vocabulary = ["s", "x", "z"]
    actions = [["z", "x"], ["s", "z"], [], ["s"]]
    encoded = np.array([[0, 1, 1], [1, 0, 1], [0, 0, 0], [1, 0, 0]],
                       dtype=np.bool_)
    rows = []
    for seed, pixels in [(11, [0, 20, 40, 60, 80]), (22, [100, 120, 140, 160, 255])]:
        frames = np.array(pixels, dtype=np.uint8).reshape(5, 1, 1, 1)
        filename = f"{seed}.npz"
        Recording("reference", {}, seed, actions, frames).save(
            collection, filename=filename
        )
        np.savez_compressed(commands / filename, actions=encoded)
        rows.append({"file": filename, "seed": seed, "transitions": 4})

    def create(history_length):
        """Fixer la longueur du contexte sans changer les images de référence."""
        metadata = {
            "version": 1, "collection": "../collection", "keys": vocabulary,
            "history_length": history_length, "frame_shape": [1, 1, 1],
            "pixel_min": 0, "pixel_max": 255, "splits": {"train": rows},
        }
        (directory / "splits.json").write_text(json.dumps(metadata), encoding="utf-8")
        return EpisodeDataset(directory, "train")

    return create


@pytest.mark.parametrize("history_length, expected", [
    (1, [[0], [60], [100], [140]]),
    (2, [[0, 0], [40, 60], [100, 100], [120, 140]]),
    (4, [[0, 0, 0, 0], [0, 20, 40, 60], [100, 100, 100, 100], [100, 100, 120, 140]]),
    (10, [[0] * 10, [0] * 7 + [20, 40, 60],
          [100] * 10, [100] * 8 + [120, 140]]),
], ids=["one", "two", "four", "ten"])
def test_episode_histories(prepare_reference, history_length, expected):
    """Ne pas mélanger deux épisodes et garder la commande qui produit la cible."""
    dataset = prepare_reference(history_length)
    assert len(dataset) == 8
    # Début A, dernier pas A, début B, puis troisième pas B.
    samples = [(0, [0, 1, 1], 20), (3, [1, 0, 0], 80),
               (4, [0, 1, 1], 120), (6, [0, 0, 0], 160)]
    for (index, action, target), images in zip(samples, expected, strict=True):
        history, command, next_frame = dataset[index]
        assert history.shape == (history_length, 1, 1, 1)
        torch.testing.assert_close(history.flatten(), torch.tensor(images) / 255)
        torch.testing.assert_close(command, torch.tensor(action, dtype=torch.float32))
        torch.testing.assert_close(next_frame, torch.tensor([[[target / 255]]]))


def test_episode_cache(prepare_reference):
    """Charger un seul épisode jusqu'au prochain changement de contexte."""
    with patch("utils.dataset.load", wraps=load) as reader:
        dataset = prepare_reference(2)
        reader.assert_not_called()
        dataset[0]
        dataset[1]
        assert reader.call_count == 1
        dataset[4]
        assert reader.call_count == 2
        dataset[0]
        assert reader.call_count == 3


def test_model_input_types(prepare_reference):
    """N'exposer que trois tenseurs flottants avec les valeurs normalisées."""
    dataset = prepare_reference(1)
    first, action, _ = dataset[0]
    _, _, last = dataset[7]
    assert len(dataset[0]) == 3
    assert first.dtype == action.dtype == last.dtype == torch.float32
    torch.testing.assert_close(first, torch.zeros((1, 1, 1, 1)))
    torch.testing.assert_close(last, torch.ones((1, 1, 1)))
    torch.testing.assert_close(action, torch.tensor([0., 1., 1.]))
