"""Vérifier les fins de match et le décompte des contacts de Pong."""

import tomllib
from pathlib import Path

import pytest

from environments.pong.controller import Parameters
from environments.pong.diagnostics import Diagnostics
from environments.pong.physics import Ball
from scripts.collect import summarize
from utils.collection import collect_episodes
from utils.recording import load


def test_three_matches_at_step_limit(tmp_path):
    """Conserver les trois matchs à 0–0 et compter quinze transitions."""
    with Path(__file__).with_name("config.toml").open("rb") as file:
        config = tomllib.load(file)
    config["experiment"].update(game="pong", data_dir=str(tmp_path))
    config["collection"] = {"episodes": 3}
    config["games"]["pong"]["max_episode_steps"] = 5
    rows = list(collect_episodes(config, tmp_path, Parameters()))
    files = sorted(tmp_path.glob("*.npz"))
    assert [path.name for path in files] == ["000001.npz", "000002.npz", "000003.npz"]
    for path in files:
        match = load(path)
        assert len(match.actions) == 5
        assert len(match.frames) == 6
    summary = summarize(rows, seconds=1)
    assert summary["transitions"] == 15
    assert summary["diagnostics"]["limit_reached"] == 3


@pytest.mark.parametrize("y, score, contacts", [
    (25, [0, 0], 1),
    (19, [0, 1], 0),
], ids=["paddle_hit", "new_serve"])
def test_horizontal_reversal(game, y, score, contacts):
    """Distinguer rebond et nouveau service malgré la même inversion horizontale."""
    # La raquette commence à 22. Après le pas, la balle couvre 26–27 ou 20–21.
    game.ball = Ball(x=4, y=y, dx=-1, dy=1)
    diagnostics = Diagnostics(game)
    game.step([])
    diagnostics.observe(game)
    assert game.scores == score
    assert game.ball.dx == 1
    assert diagnostics.contacts == contacts
