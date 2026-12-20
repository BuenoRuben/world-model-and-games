"""Tester la physique sans affichage ni temporisation."""

import pytest

from environments.pong.game import Rally

IDLE = ("idle", "idle")


def test_binary_and_reproducible():
    a, b = Rally(seed=37), Rally(seed=37)
    for _ in range(3):
        assert a.reset() == b.reset()
        for i in range(120):
            actions = ("up", "down") if i < 50 else IDLE
            frame, done = a.step(actions)
            assert (frame, done) == b.step(actions)
            assert len(frame) == 64 * 48
            assert set(frame) == {0, 1}
            if done:
                break


def test_paddle_bounds():
    game = Rally()
    for _ in range(24):
        game.step(("up", "down"))
    assert game.paddles == [0, game.height - game.length]


@pytest.mark.parametrize("y, dy", [(0, -1), (46, 1)])
def test_wall(y, dy):
    game = Rally()
    game.y, game.dy = y, dy
    game.step(IDLE)
    assert (game.y, game.dy) == (y - dy, -dy)


@pytest.mark.parametrize("x, dx", [(2, -1), (60, 1)])
def test_directed_return(x, dx):
    game = Rally()
    game.x, game.dx, game.y, game.dy = x, dx, 22, 1
    _, done = game.step(("up", "up"))
    assert not done
    assert (game.x, game.dx, game.dy) == (x - dx, -dx, -1)


@pytest.mark.parametrize("x, dx", [(2, -1), (60, 1)])
def test_miss_and_reset(x, dx):
    game = Rally()
    game.x, game.dx, game.y, game.dy = x, dx, 0, 1
    assert not game.step(IDLE)[1]
    assert game.step(IDLE)[1]
    with pytest.raises(RuntimeError):
        game.step(IDLE)
    assert game.reset() == game.frame()
    assert not game.done
    assert game.x == 31


def test_invalid_action():
    game = Rally()
    with pytest.raises(ValueError):
        game.step(("unknown", "idle"))
