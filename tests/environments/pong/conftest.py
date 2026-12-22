"""Fournir un nouveau match pour chaque cas."""

import pytest

from .fabrique import fabriquer_jeu


@pytest.fixture
def jeu():
    """Isoler l'état de chaque scénario."""
    return fabriquer_jeu()
