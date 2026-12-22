"""Partitionner les épisodes complets avant de construire les historiques."""

import json
import math
from bisect import bisect_right
from importlib import import_module
from pathlib import Path
from random import Random
from itertools import accumulate

import numpy as np
import pygame
import torch
from torch.utils.data import Dataset

from utils.recording import load


SPLITS = ("train", "validation", "test")


def split_episodes(episodes: list[dict], fractions: dict, seed: int) -> dict:
    """Répartir les épisodes en gardant les graines répétées dans un seul groupe."""
    if not episodes:
        raise ValueError("La collecte ne contient aucun épisode")
    if len({row["file"] for row in episodes}) != len(episodes):
        raise ValueError("La collecte contient des fichiers d'épisode dupliqués")
    if len(episodes) <= 2:
        return {"train": list(episodes), "validation": [], "test": []}
    by_seed = {}
    for row in episodes:
        by_seed.setdefault(row["seed"], []).append(row)
    groups = list(by_seed.values())
    Random(seed).shuffle(groups)
    rows = [row for group in groups for row in group]
    quotas = [len(rows) * fractions[f"{split}_fraction"] for split in SPLITS]
    sizes = [math.floor(quota) for quota in quotas]
    order = sorted(range(len(SPLITS)), key=lambda i: quotas[i] - sizes[i], reverse=True)
    for i in order[:len(rows) - sum(sizes)]:
        sizes[i] += 1
    result = {}
    boundaries = [0, *accumulate(len(group) for group in groups)]
    start = target = 0
    for split, size in zip(SPLITS, sizes, strict=True):
        target += size
        # Choisir la frontière de groupe la plus proche de la taille souhaitée.
        # À distance égale, garder la première frontière.
        end = min(boundaries, key=lambda boundary: abs(boundary - target))
        result[split] = rows[start:end]
        start = end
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


class EpisodeDataset(Dataset):
    """Fournir un historique, la commande courante et l'image suivante."""

    def __init__(self, directory: Path, split: str):
        """Lire les indices sans décompresser les épisodes."""
        self.directory = Path(directory)
        metadata = json.loads(
            (self.directory / "splits.json").read_text(encoding="utf-8")
        )
        self.collection = self.directory / metadata["collection"]
        self.history_length = metadata["history_length"]
        self.vocabulary = metadata["keys"]
        self.frame_shape = tuple(metadata["frame_shape"])
        self.pixel_min = metadata["pixel_min"]
        self.pixel_max = metadata["pixel_max"]
        self.episodes = metadata["splits"][split]
        self.ends = list(accumulate(row["transitions"] for row in self.episodes))
        self.cached_episode = None
        self.frames = None
        self.commands = None

    def __len__(self) -> int:
        """Compter toutes les transitions, y compris au début et à la fin."""
        return self.ends[-1] if self.ends else 0

    def _load_episode(self, episode: int) -> None:
        """Remplacer le seul épisode en mémoire et vérifier ses dimensions."""
        if self.cached_episode == episode:
            return
        row = self.episodes[episode]
        path = self.collection / row["file"]
        self.cached_episode = self.frames = self.commands = None
        match = load(path)
        frames = match.render()
        with np.load(self.directory / "actions" / row["file"],
                     allow_pickle=False) as archive:
            commands = archive["actions"]
        if (match.seed != row["seed"]
                or frames.shape != (row["transitions"] + 1, *self.frame_shape)
                or frames.dtype != np.uint8
                or commands.shape != (row["transitions"], len(self.vocabulary))
                or commands.dtype != np.bool_):
            raise ValueError(f"Dimensions ou types inattendus : {path}")
        self.frames, self.commands = frames, commands
        self.cached_episode = episode

    def _normalize(self, frames: np.ndarray) -> torch.Tensor:
        """Convertir les pixels dans [0, 1] à partir de la plage du jeu."""
        return ((torch.from_numpy(frames).float() - self.pixel_min)
                / (self.pixel_max - self.pixel_min))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        """Produire F[t-H+1:t+1], A[t] et F[t+1] dans le même épisode."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        step = index - (self.ends[episode - 1] if episode else 0)
        self._load_episode(episode)
        indices = np.maximum(0, np.arange(step - self.history_length + 1, step + 1))
        history = self._normalize(self.frames[indices])
        command = torch.from_numpy(self.commands[step]).float()
        target = self._normalize(self.frames[step + 1])
        return history, command, target
