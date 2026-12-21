"""Contrôler les choix des deux raquettes avec des probabilités déterministes."""

import pytest

from environments.pong.controller import Controller, Parameters


@pytest.mark.parametrize("overrides", [
    {"min_hold_steps": 0},
    {"min_hold_steps": 8, "max_hold_steps": 3},
    {"toward_probability": 1.1},
    {"extra_key_probability": -0.1},
], ids=["zero_hold", "inverted_range", "above_one", "below_zero"])
def test_invalid_parameters(overrides):
    """Refuser les réglages incohérents avant le premier tirage."""
    with pytest.raises(ValueError):
        Parameters(**overrides)


def _controller(**overrides):
    """Neutraliser les touches supplémentaires sauf demande explicite du scénario."""
    settings = {"extra_key_probability": 0} | overrides
    return Controller(seed=42, parameters=Parameters(**settings))


@pytest.mark.parametrize("settings, expected", [
    ({"toward_probability": 1}, ["up", "z"]),
    ({"toward_probability": 0, "away_if_not_toward": 1}, ["down", "s"]),
    ({"toward_probability": 0, "away_if_not_toward": 0, "both_if_stationary": 0}, []),
    ({"toward_probability": 0, "away_if_not_toward": 0, "both_if_stationary": 1},
     ["down", "s", "up", "z"]),
    ({"toward_probability": 0, "away_if_not_toward": 0, "both_if_stationary": 0,
      "extra_keys": ("x", "a", "space"), "extra_key_probability": 1},
     ["a", "space", "x"]),
], ids=["toward", "away", "idle", "opposing", "extra_keys"])
def test_command_above_both_paddles(game, settings, expected):
    """Distinguer les commandes, même quand les déplacements sont identiques."""
    game.ball.y = 10
    keys = _controller(**settings).choose_action(game)
    assert sorted(keys) == expected


def test_independent_paddles(game):
    """Avec les centres à 15 et 35, viser la balle à 27 en sens opposés."""
    game.paddles = [10, 30]
    game.ball.y = 26
    keys = _controller(toward_probability=1).choose_action(game)
    assert sorted(keys) == ["s", "up"]


def test_aligned_centers(game):
    """À égalité des centres, décider d'une direction pour chaque raquette."""
    game.paddles = [22, 22]  # 22 + 10 / 2 = 27
    game.ball.y = 26  # 26 + 2 / 2 = 27
    keys = _controller(toward_probability=1).choose_action(game)
    assert len(keys) == 2
    assert len({"z", "s"}.intersection(keys)) == 1
    assert len({"up", "down"}.intersection(keys)) == 1


def test_hold_three_steps(game):
    """Garder la direction initiale trois pas puis réagir au quatrième."""
    controller = _controller(min_hold_steps=3, max_hold_steps=3, toward_probability=1)
    game.ball.y = 10
    assert sorted(controller.choose_action(game)) == ["up", "z"]
    game.ball.y = 40
    for _ in range(2):
        assert sorted(controller.choose_action(game)) == ["up", "z"]
    assert sorted(controller.choose_action(game)) == ["down", "s"]
