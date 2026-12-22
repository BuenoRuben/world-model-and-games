"""Vérifier les invariants de collecte indépendants du jeu."""

from scripts.collecter import resumer
from utils.collecte import graines_episodes


def test_graines_episodes():
    """Retrouver les trois paires sans réutiliser de graine entre jeu et contrôleur."""
    paires = list(graines_episodes(42, 3))
    assert len(paires) == 3
    assert paires == list(graines_episodes(42, 3))
    assert len({graine for jeu, agent in paires for graine in (jeu, agent)}) == 6


def test_frequences_touches():
    """Compter les pas, y compris les touches simultanées et le pas sans touche."""
    # Premier épisode [z], [z, s], []. Second épisode [x].
    episodes = [
        {"transitions": 3, "comptes_touches": {"z": 2, "s": 1},
         "diagnostics": {}, "octets": 100},
        {"transitions": 1, "comptes_touches": {"x": 1},
         "diagnostics": {}, "octets": 50},
    ]
    bilan = resumer(episodes, secondes=1)
    assert bilan["frequences_touches"] == {"z": 0.5, "s": 0.25, "x": 0.25}
