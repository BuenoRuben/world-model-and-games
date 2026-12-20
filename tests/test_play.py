"""Contrôler le lanceur et les touches sans ouvrir de fenêtre."""

from unittest.mock import patch

import pytest

from environments.pong.play import commands
from scripts.play import main


@pytest.mark.parametrize("keys, expected", [
    (set(), ("idle", "idle")),
    ({"z", "down"}, ("up", "down")),
    ({"s", "up"}, ("down", "up")),
    ({"z", "s", "up"}, ("idle", "up")),
])
def test_commands(keys, expected):
    assert commands(keys) == expected


def test_launcher():
    config = {"experiment": {"game": "demo"}}
    with patch("scripts.play.load_config", return_value=config):
        with patch("scripts.play.import_module") as module:
            main()
    module.assert_called_once_with("environments.demo.play")
    module.return_value.play.assert_called_once_with(config)
