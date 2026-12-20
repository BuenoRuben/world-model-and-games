"""Garantir l'alignement temporel indépendamment du jeu."""

import pytest

from utils.sequence import Sequence


def test_transitions():
    frames = (b"ab", b"cd", b"ef")
    actions = (("up",), ("idle",))
    sequence = Sequence(2, 1, frames, actions)
    assert list(sequence.transitions()) == [
        (b"ab", ("up",), b"cd"),
        (b"cd", ("idle",), b"ef"),
    ]


@pytest.mark.parametrize("frames, actions", [
    ((), ()),
    ((b"ab",), (("up",),)),
    ((b"a",), ()),
    ((b"ab", b"cd", b"ef"), (("up",), ("idle", "up"))),
])
def test_invalid_sequence(frames, actions):
    with pytest.raises(ValueError):
        Sequence(2, 1, frames, actions)
