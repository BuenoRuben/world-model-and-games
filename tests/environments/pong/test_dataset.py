"""Conserver les pressions simultanées de Pong dans le dataset."""

import json
from pathlib import Path

from environments.pong.game import Pong
from scripts.prepare_dataset import prepare_dataset
from utils.config import load_config
from utils.dataset import EpisodeDataset
from utils.recording import Recorder


def test_opposing_and_unknown_keys(tmp_path):
    """Z et S annulent leur mouvement, mais restent actifs avec la touche X."""
    reference = Path(__file__).with_name("config.toml")
    settings = reference.read_text(encoding="utf-8").replace(
        "[experiment]\nseed = 42",
        '[experiment]\ngame = "pong"\nseed = 17\n'
        'data_dir = "data"\nresults_dir = "results"',
    ).replace("max_episode_steps = 3000", "max_episode_steps = 1")
    settings += (
        "\n[dataset]\ntrain_fraction = 0.8\n"
        "validation_fraction = 0.1\ntest_fraction = 0.1\n"
    )
    path = tmp_path / "pipeline.toml"
    path.write_text(settings, encoding="utf-8")
    config = load_config(path)
    game = Pong(config)
    recorder = Recorder(config, game.render().numpy())
    initial = game.paddles.copy()
    keys = ["z", "s", "x"]
    frame, done = game.step(keys)
    assert done
    assert game.paddles == initial
    recorder.append(keys, frame.numpy())
    collection = tmp_path / "collection"
    filename = "000001.npz"
    recorder.save(collection / filename)
    manifest = {"game": "pong", "episodes": [
        {"file": filename, "seed": 17, "transitions": 1,
         "key_counts": {"z": 1, "s": 1, "x": 1}},
    ]}
    (collection / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dataset = EpisodeDataset(prepare_dataset(collection, "dataset", path), "train")
    _, command, _ = dataset[0]
    active = {key for key, value in zip(dataset.vocabulary, command) if value}
    assert active == {"z", "s", "x"}
