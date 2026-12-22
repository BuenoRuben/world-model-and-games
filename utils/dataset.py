"""Partitionner les épisodes complets avant de construire les historiques."""

import math
from random import Random


SPLITS = ("train", "validation", "test")


def split_episodes(episodes: list[dict], fractions: dict, seed: int) -> dict:
    """Répartir des graines uniques, avec arrondi par les plus grands restes."""
    if not episodes:
        raise ValueError("La collecte ne contient aucun épisode")
    if len({row["seed"] for row in episodes}) != len(episodes):
        raise ValueError("La collecte contient des graines d'épisode dupliquées")
    if len({row["file"] for row in episodes}) != len(episodes):
        raise ValueError("La collecte contient des fichiers d'épisode dupliqués")
    rows = sorted(episodes, key=lambda row: row["seed"])
    Random(seed).shuffle(rows)
    quotas = [len(rows) * fractions[f"{split}_fraction"] for split in SPLITS]
    sizes = [math.floor(quota) for quota in quotas]
    order = sorted(range(len(SPLITS)), key=lambda i: quotas[i] - sizes[i], reverse=True)
    for i in order[:len(rows) - sum(sizes)]:
        sizes[i] += 1
    result = {}
    start = 0
    for split, size in zip(SPLITS, sizes, strict=True):
        result[split] = rows[start:start + size]
        start += size
    return result
