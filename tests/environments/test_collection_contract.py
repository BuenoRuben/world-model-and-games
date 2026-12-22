"""Exécuter les mêmes vérifications de collecte pour chaque environnement."""

import json
import tomllib
from collections import Counter
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.collect import collect
from utils.collection import collect_episodes
from utils.config import available_games
from utils.recording import load

GAMES = available_games()


@pytest.fixture(params=GAMES)
def collect_game(request, tmp_path):
    """Utiliser les paramètres de référence du jeu et isoler les sorties."""
    name = request.param
    path = Path(__file__).parent / name / "config.toml"
    with path.open("rb") as file:
        config = tomllib.load(file)
    config["experiment"].update(game=name, seed=42, data_dir=str(tmp_path))
    controller = import_module(f"environments.{name}.controller")

    def run(folder, count=1, save_frames=True):
        """Charger les épisodes produits dans un dossier réservé au lancement."""
        config["collection"] = {"episodes": count}
        config["recording"] = {"save_frames": save_frames}
        directory = tmp_path / folder
        rows = list(collect_episodes(config, directory, controller.Parameters()))
        assert len(rows) == count
        return [load(directory / row["file"]) for row in rows]

    return run


if GAMES:
    def test_reproducible_collection(collect_game):
        """Reproduire les graines, commandes et pixels des trois épisodes."""
        first = collect_game("first", count=3)
        second = collect_game("second", count=3)
        for original, copy in zip(first, second, strict=True):
            assert original.seed == copy.seed
            assert original.actions == copy.actions
            np.testing.assert_array_equal(original.frames, copy.frames, strict=True)

    def test_collection_without_frames(collect_game):
        """Retrouver toutes les images du même épisode depuis ses commandes."""
        original, = collect_game("full")
        compact, = collect_game("compact", save_frames=False)
        assert compact.frames is None
        assert original.actions == compact.actions
        np.testing.assert_array_equal(compact.render(), original.frames, strict=True)

    def test_headless_collection(collect_game):
        """Collecter un épisode sans autoriser la création de fenêtre Pygame."""
        with patch("pygame.display.set_mode", side_effect=AssertionError) as window:
            collect_game("headless")
            window.assert_not_called()

    @pytest.mark.parametrize("name", GAMES)
    def test_collection_archive(name, tmp_path):
        """Conserver les paramètres utilisés et le bilan des deux épisodes."""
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
        path = tmp_path / "pipeline.toml"
        path.write_text(settings, encoding="utf-8")
        directory = collect(path)
        run = tmp_path / "results" / directory.name
        assert (run / "pipeline.toml").read_bytes() == path.read_bytes()
        metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        assert metadata["seed"] == 17
        controller = import_module(f"environments.{name}.controller")
        parameters = json.loads((run / "collection.json").read_text(encoding="utf-8"))
        # JSON transforme les tuples (par exemple les touches) en listes.
        assert parameters == json.loads(json.dumps(asdict(controller.Parameters())))

        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["game"] == name
        assert manifest["run"] == run.name
        rows = manifest["episodes"]
        files = sorted(directory.glob("*.npz"))
        assert len(rows) == len(files) == 2
        assert [row["file"] for row in rows] == [file.name for file in files]
        lengths = []
        sizes = []
        frequencies = Counter()
        diagnostics = Counter()
        for row, file in zip(rows, files, strict=True):
            episode = load(file)
            assert episode.game == name
            assert episode.seed == row["seed"]
            assert episode.settings == tomllib.loads(settings)["games"][name]
            assert len(episode.actions) == row["transitions"]
            assert len(episode.frames) == len(episode.actions) + 1
            lengths.append(len(episode.actions))
            sizes.append(file.stat().st_size)
            keys = Counter(key for action in episode.actions for key in action)
            assert row["key_counts"] == keys
            assert row["bytes"] == sizes[-1]
            frequencies.update(keys)
            diagnostics.update(row["diagnostics"])

        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        assert summary["episodes"] == 2
        assert summary["transitions"] == sum(lengths)
        assert summary["min_steps"] == min(lengths)
        assert summary["max_steps"] == max(lengths)
        assert summary["mean_steps"] == sum(lengths) / 2
        assert summary["npz_bytes"] == sum(sizes)
        assert summary["diagnostics"] == diagnostics
        assert summary["key_frequencies"] == {
            key: count / sum(lengths) for key, count in frequencies.items()
        }
        assert summary["seconds"] > 0
