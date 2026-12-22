"""Conserver les commandes d'un match et, en option, ses images."""

import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from uuid import uuid4

import numpy as np

from utils.config import jeux_disponibles
from utils.formats import reglages_jeu


@dataclass
class Enregistrement:
    """La commande d'indice t transforme l'image t en image t + 1."""

    jeu: str
    reglages: dict
    graine: int
    commandes: list[list[str]]
    images: np.ndarray | None = None

    def __post_init__(self):
        """Refuser les commandes mal formées et les images désynchronisées."""
        if not isinstance(self.commandes, list) or not self.commandes:
            raise ValueError("Il faut au moins une commande")
        for touches in self.commandes:
            if (not isinstance(touches, list)
                    or not all(isinstance(k, str) for k in touches)):
                raise ValueError("Une commande doit être une liste de touches")
        images = self.images
        if images is None:
            return
        if images.ndim != 4 or images.dtype != np.uint8 or min(images.shape) < 1:
            raise ValueError("Images uint8 (temps, canaux, hauteur, largeur)")
        if len(images) != len(self.commandes) + 1:
            raise ValueError("Il faut T + 1 images pour T commandes")

    def sauvegarder(self, dossier: Path, *, nom_fichier: str | None = None) -> Path:
        """Écrire un match complet sans sérialisation d'objets Python."""
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / (nom_fichier or f"{uuid4().hex}.npz")
        images = {} if self.images is None else {"images": self.images}
        np.savez_compressed(
            chemin, version=2, jeu=self.jeu, reglages=json.dumps(self.reglages),
            graine=self.graine, commandes=json.dumps(self.commandes), **images
        )
        return chemin

    def rendre(self) -> np.ndarray:
        """Lire les images ou rejouer le match avec les règles archivées."""
        if self.images is not None:
            return self.images
        if self.jeu not in jeux_disponibles():
            raise ValueError(f"Jeu indisponible pour la relecture : {self.jeu}")
        module = import_module(f"environnements.{self.jeu}.jeu")
        jeu = module.creer_jeu(self.reglages, self.graine)
        images = [jeu.rendre().numpy()]
        for pas, touches in enumerate(self.commandes, start=1):
            image, termine = jeu.avancer(touches)
            if termine != (pas == len(self.commandes)):
                raise ValueError("Fin de match incompatible avec les commandes")
            images.append(image.numpy())
        return np.stack(images)


class Enregistreur:
    """Collecter les commandes avec ou sans les pixels du match."""

    def __init__(self, config: dict, initiale: np.ndarray):
        """Lire le choix de stockage avant le premier pas."""
        self.experience = config["experience"]
        self.reglages = config.get("jeux", {}).get(self.experience["jeu"], {})
        sauvegarder_images = config.get("enregistrement", {}).get(
            "sauvegarder_images", True
        )
        self.images = [initiale] if sauvegarder_images else None
        self.commandes = []

    def ajouter(self, touches: list[str], pixels: np.ndarray) -> None:
        """Conserver les touches du pas et éventuellement l'image obtenue."""
        self.commandes.append(touches.copy())
        if self.images is not None:
            self.images.append(pixels)

    def sauvegarder(self, chemin: Path | None = None) -> Path:
        """Écrire le match terminé dans le dossier du jeu."""
        jeu = self.experience["jeu"]
        match = Enregistrement(
            jeu=jeu,
            reglages=self.reglages,
            graine=self.experience["graine"],
            commandes=self.commandes,
            images=np.stack(self.images) if self.images is not None else None,
        )
        if chemin is not None:
            return match.sauvegarder(chemin.parent, nom_fichier=chemin.name)
        return match.sauvegarder(Path(self.experience["dossier_donnees"]) / jeu)


def charger(chemin: Path, *, inclure_images: bool = True) -> Enregistrement:
    """Lire le fichier sans simulateur, avec ou sans les pixels archivés."""
    with np.load(chemin, allow_pickle=False) as archive:
        version = archive["version"].item()
        if version == 1:
            jeu = archive["game"].item()
            return Enregistrement(
                jeu=jeu,
                reglages=reglages_jeu(jeu, json.loads(archive["settings"].item())),
                graine=int(archive["seed"].item()),
                commandes=json.loads(archive["actions"].item()),
                images=(archive["frames"]
                        if inclure_images and "frames" in archive else None),
            )
        if version != 2:
            raise ValueError("Version d'enregistrement inconnue")
        return Enregistrement(
            jeu=archive["jeu"].item(),
            reglages=json.loads(archive["reglages"].item()),
            graine=int(archive["graine"].item()),
            commandes=json.loads(archive["commandes"].item()),
            images=(archive["images"]
                    if inclure_images and "images" in archive else None),
        )
