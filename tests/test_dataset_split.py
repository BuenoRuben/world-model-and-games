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


def test_repeated_episode_seed():
    """Garder deux matchs distincts ayant la même graine dans une partition."""
    rows = _episodes(4)
    rows[1]["seed"] = rows[0]["seed"]
    fractions = {"train_fraction": 0.5, "validation_fraction": 0.25,
                 "test_fraction": 0.25}
    partitions = split_episodes(rows, fractions, 42)
    # Le mélange des trois groupes donne le singleton 2, le groupe 0 et 1,
    # puis le singleton 3. La coupure souhaitée après 2 épisodes tomberait
    # au milieu du groupe. Les frontières voisines 1 et 3 sont à égalité.
    assert partitions == {
        "train": [rows[2]],
        "validation": [rows[0], rows[1]],
        "test": [rows[3]],
    }
