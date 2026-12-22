"""Partitionner les épisodes complets avant de construire les historiques."""

import math
from importlib import import_module
from pathlib import Path
from random import Random

import numpy as np
import pygame

from utils.recording import load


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


def keyboard_vocabulary(episodes: list[dict]) -> list[str]:
    """Définir un ordre stable, avec toutes les touches nommées et observées."""
    keys = {pygame.key.name(code) for name, code in vars(pygame).items()
            if name.startswith("K_")}
    keys.discard("")
    for row in episodes:
        keys.update(row["key_counts"])
    return sorted(keys)


def encode_actions(actions: list[list[str]], vocabulary: list[str]) -> np.ndarray:
    """Conserver les pressions simultanées dans un tableau booléen fixe."""
    lookup = {key: column for column, key in enumerate(vocabulary)}
    encoded = np.zeros((len(actions), len(vocabulary)), dtype=np.bool_)
    for step, keys in enumerate(actions):
        for key in keys:
            encoded[step, lookup[key]] = True
    return encoded


def prepare_actions(collection: Path, directory: Path, episodes: list[dict],
                    game_name: str) -> dict:
    """Écrire les commandes compressées et les caractéristiques visuelles."""
    vocabulary = keyboard_vocabulary(episodes)
    output = directory / "actions"
    output.mkdir()
    module = import_module(f"environments.{game_name}.game")
    settings = None
    for row in episodes:
        match = load(collection / row["file"], include_frames=False)
        if (match.game != game_name or match.seed != row["seed"]
                or len(match.actions) != row["transitions"]):
            raise ValueError(f"Enregistrement incompatible : {row['file']}")
        if settings is None:
            settings = match.settings
            game = module.create_game(settings, match.seed)
        elif match.settings != settings:
            raise ValueError("La collecte mélange des réglages de jeu différents")
        commands = encode_actions(match.actions, vocabulary)
        np.savez_compressed(output / row["file"], actions=commands)
    return {
        "keys": vocabulary,
        "frame_shape": [game.channels, game.height, game.width],
        "pixel_min": game.pixel_min,
        "pixel_max": game.pixel_max,
    }
