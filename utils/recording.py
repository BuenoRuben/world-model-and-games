"""Conserver les commandes d'un match et, en option, ses images."""

import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from uuid import uuid4

import numpy as np

from utils.config import available_games


@dataclass
class Recording:
    """La commande d'indice t transforme l'image t en image t + 1."""

    game: str
    settings: dict
    seed: int
    actions: list[list[str]]
    frames: np.ndarray | None = None

    def __post_init__(self):
        """Refuser les commandes mal formées et les images désynchronisées."""
        if not isinstance(self.actions, list) or not self.actions:
            raise ValueError("Il faut au moins une commande")
        for keys in self.actions:
            if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
                raise ValueError("Une commande doit être une liste de touches")
        frames = self.frames
        if frames is None:
            return
        if frames.ndim != 4 or frames.dtype != np.uint8 or min(frames.shape) < 1:
            raise ValueError("Images uint8 (temps, canaux, hauteur, largeur)")
        if len(frames) != len(self.actions) + 1:
            raise ValueError("Il faut T + 1 images pour T commandes")

    def save(self, directory: Path, *, filename: str | None = None) -> Path:
        """Écrire un match complet sans sérialisation d'objets Python."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (filename or f"{uuid4().hex}.npz")
        images = {} if self.frames is None else {"frames": self.frames}
        np.savez_compressed(
            path, version=1, game=self.game, settings=json.dumps(self.settings),
            seed=self.seed, actions=json.dumps(self.actions), **images
        )
        return path

    def render(self) -> np.ndarray:
        """Lire les images ou rejouer le match avec les règles archivées."""
        if self.frames is not None:
            return self.frames
        if self.game not in available_games():
            raise ValueError(f"Jeu indisponible pour la relecture : {self.game}")
        module = import_module(f"environments.{self.game}.game")
        game = module.create_game(self.settings, self.seed)
        images = [game.render().numpy()]
        for step, keys in enumerate(self.actions, start=1):
            frame, done = game.step(keys)
            if done != (step == len(self.actions)):
                raise ValueError("Fin de match incompatible avec les commandes")
            images.append(frame.numpy())
        return np.stack(images)


class Recorder:
    """Collecter les commandes avec ou sans les pixels du match."""

    def __init__(self, config: dict, initial: np.ndarray):
        """Lire le choix de stockage avant le premier pas."""
        self.experiment = config["experiment"]
        self.settings = config.get("games", {}).get(self.experiment["game"], {})
        save_frames = config.get("recording", {}).get("save_frames", True)
        self.frames = [initial] if save_frames else None
        self.actions = []

    def append(self, keys: list[str], pixels: np.ndarray) -> None:
        """Conserver les touches du pas et éventuellement l'image obtenue."""
        self.actions.append(keys.copy())
        if self.frames is not None:
            self.frames.append(pixels)

    def save(self, path: Path | None = None) -> Path:
        """Écrire le match terminé dans le dossier du jeu."""
        game = self.experiment["game"]
        match = Recording(
            game=game,
            settings=self.settings,
            seed=self.experiment["seed"],
            actions=self.actions,
            frames=np.stack(self.frames) if self.frames is not None else None,
        )
        if path is not None:
            return match.save(path.parent, filename=path.name)
        return match.save(Path(self.experiment["data_dir"]) / game)


def load(path: Path, *, include_frames: bool = True) -> Recording:
    """Lire le fichier sans simulateur, avec ou sans les pixels archivés."""
    with np.load(path, allow_pickle=False) as archive:
        if archive["version"].item() != 1:
            raise ValueError("Version d'enregistrement inconnue")
        return Recording(
            game=archive["game"].item(),
            settings=json.loads(archive["settings"].item()),
            seed=int(archive["seed"].item()),
            actions=json.loads(archive["actions"].item()),
            frames=(archive["frames"]
                    if include_frames and "frames" in archive else None),
        )
