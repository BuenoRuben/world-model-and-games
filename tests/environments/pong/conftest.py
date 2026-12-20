"""Fournir un nouveau match pour chaque cas."""

import pytest

from .factory import make_game


@pytest.fixture
def game():
    """Isoler l'état de chaque scénario."""
    return make_game()
