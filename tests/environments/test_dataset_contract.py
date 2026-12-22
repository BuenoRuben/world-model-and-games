"""Exécuter la préparation et la lecture pour chaque environnement détecté."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.collect import collect
from scripts.prepare_dataset import prepare_dataset
from utils.config import available_games
from utils.dataset import EpisodeDataset
from utils.recording import load

GAMES = available_games()


if GAMES:
    @pytest.mark.parametrize("name", GAMES)
    @pytest.mark.parametrize("save_frames", [True, False], ids=["archived", "replayed"])
    def test_dataset_from_collection(name, save_frames, tmp_path):
        """Comparer les entrées aux épisodes de référence avec images archivées."""
        reference = Path(__file__).parent / name / "config.toml"
        settings = reference.read_text(encoding="utf-8").replace(
            "[experiment]\nseed = 42",
            f'[experiment]\ngame = "{name}"\nseed = 17\n'
            'data_dir = "data"\nresults_dir = "results"',
        )
        settings += (
            "\n[collection]\nepisodes = 2\n"
            "[recording]\nsave_frames = true\n"
            "[dataset]\ntrain_fraction = 0.8\n"
            "validation_fraction = 0.1\ntest_fraction = 0.1\n"
        )
        config = tmp_path / "pipeline.toml"
        config.write_text(settings, encoding="utf-8")
        full = collect(config, name="full")
        collection = full
        if not save_frames:
            compact = settings.replace("save_frames = true", "save_frames = false")
            config.write_text(compact, encoding="utf-8")
            collection = collect(config, name="compact")
        directory = prepare_dataset(collection, "dataset", config)
        dataset = EpisodeDataset(directory, "train")
        assert len(dataset.episodes) == 2
        expected = [load(path) for path in sorted(full.glob("*.npz"))]
        by_seed = {match.seed: match for match in expected}
        assert len(dataset) == sum(len(match.actions) for match in expected)
        assert not len(EpisodeDataset(directory, "test"))
        assert not len(EpisodeDataset(directory, "validation"))
        offset = 0
        for row in dataset.episodes:
            match = by_seed[row["seed"]]
            source = load(collection / row["file"])
            assert (source.frames is not None) == save_frames
            with np.load(directory / "actions" / row["file"]) as archive:
                assert archive["actions"].dtype == np.bool_
            frames = (match.frames.astype(np.float32) - dataset.pixel_min)
            frames /= dataset.pixel_max - dataset.pixel_min
            for step in (0, len(match.actions) - 1):
                history, action, target = dataset[offset + step]
                start = max(0, step + 1 - dataset.history_length)
                window = frames[start:step + 1]
                missing = dataset.history_length - len(window)
                padding = np.repeat(frames[:1], missing, axis=0)
                window = np.concatenate((padding, window))
                torch.testing.assert_close(history, torch.from_numpy(window))
                torch.testing.assert_close(target, torch.from_numpy(frames[step + 1]))
                active = {key for key, value in zip(dataset.vocabulary, action)
                          if value}
                assert active == set(match.actions[step])
            offset += len(match.actions)
