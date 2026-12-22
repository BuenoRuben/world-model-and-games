"""Vérifier les invariants de collecte indépendants du jeu."""

from scripts.collect import summarize
from utils.collection import episode_seeds


def test_episode_seeds():
    """Retrouver les trois paires sans réutiliser de graine entre jeu et contrôleur."""
    pairs = list(episode_seeds(42, 3))
    assert len(pairs) == 3
    assert pairs == list(episode_seeds(42, 3))
    assert len({seed for game, agent in pairs for seed in (game, agent)}) == 6


def test_key_frequencies():
    """Compter les pas, y compris les touches simultanées et le pas sans touche."""
    # Premier épisode [z], [z, s], []. Second épisode [x].
    episodes = [
        {"transitions": 3, "key_counts": {"z": 2, "s": 1},
         "diagnostics": {}, "bytes": 100},
        {"transitions": 1, "key_counts": {"x": 1}, "diagnostics": {}, "bytes": 50},
    ]
    summary = summarize(episodes, seconds=1)
    assert summary["key_frequencies"] == {"z": 0.5, "s": 0.25, "x": 0.25}
