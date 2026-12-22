"""Contrôler la répartition des épisodes indépendamment du jeu."""

import pytest

from utils.dataset import split_episodes


FRACTIONS = {"train_fraction": 0.8, "validation_fraction": 0.1, "test_fraction": 0.1}


def _episodes(count):
    """Créer des références distinctes, de longueurs volontairement différentes."""
    return [
        {"file": f"{i:06d}.npz", "seed": i, "transitions": 10 + i}
        for i in range(count)
    ]


@pytest.mark.parametrize("count, expected", [
    (10, [8, 1, 1]),
    (7, [5, 1, 1]),
], ids=["exact", "rounded"])
def test_split_counts(count, expected):
    """Respecter les proportions et affecter chaque épisode complet une fois."""
    rows = _episodes(count)
    partitions = split_episodes(rows, FRACTIONS, 42)
    counts = [len(partitions[name]) for name in ("train", "validation", "test")]
    assert counts == expected
    assigned = [row for part in partitions.values() for row in part]
    assert sorted(assigned, key=lambda row: row["seed"]) == rows


@pytest.mark.parametrize("count", [1, 2])
def test_small_collection(count):
    """Conserver les très petites collectes pour l'entraînement seul."""
    rows = _episodes(count)
    partitions = split_episodes(rows, FRACTIONS, 42)
    assert sorted(partitions["train"], key=lambda row: row["seed"]) == rows
    assert partitions["validation"] == []
    assert partitions["test"] == []


def test_duplicate_file():
    """Un fichier référencé deux fois ne doit pas compter comme deux épisodes."""
    rows = _episodes(3)
    with pytest.raises(ValueError, match="fichiers d'épisode dupliqués"):
        split_episodes(rows + [rows[0].copy()], FRACTIONS, 42)
