"""Conserver les commandes d'un match et ses images."""

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np


@dataclass
class Recording:
    """La commande d'indice t transforme l'image t en image t + 1."""

    game: str
    settings: dict
    seed: int
    actions: list[list[str]]
    frames: np.ndarray

    def __post_init__(self):
        """Refuser les commandes mal formées et les images désynchronisées."""
        if not isinstance(self.actions, list) or not self.actions:
            raise ValueError("Il faut au moins une commande")
        for keys in self.actions:
            if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
                raise ValueError("Une commande doit être une liste de touches")
        frames = self.frames
        if frames.ndim != 4 or frames.dtype != np.uint8 or min(frames.shape) < 1:
            raise ValueError("Images uint8 (temps, canaux, hauteur, largeur)")
        if len(frames) != len(self.actions) + 1:
            raise ValueError("Il faut T + 1 images pour T commandes")

    def save(self, directory: Path) -> Path:
        """Écrire un match complet sans sérialisation d'objets Python."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{uuid4().hex}.npz"
        np.savez_compressed(
            path, version=1, game=self.game, settings=json.dumps(self.settings),
            seed=self.seed, actions=json.dumps(self.actions), frames=self.frames
        )
        return path


def load(path: Path) -> Recording:
    """Lire le fichier sans charger le simulateur."""
    with np.load(path, allow_pickle=False) as archive:
        if archive["version"].item() != 1:
            raise ValueError("Version d'enregistrement inconnue")
        return Recording(
            game=archive["game"].item(),
            settings=json.loads(archive["settings"].item()),
            seed=int(archive["seed"].item()),
            actions=json.loads(archive["actions"].item()),
            frames=archive["frames"],
        )
