"""Lire les fenêtres d’un épisode et conserver leurs reconstructions sur CPU."""

import json
from pathlib import Path

import torch

from models.autoencoders import charger_autoencodeur
from utils.config import charger_config, dossier_dataset
from utils.dataset import DatasetEpisodes
from utils.entrainer_autoencodeur import choisir_device


PARTITIONS = ("test", "validation", "entrainement")


class SourceAE:
    """Réunir les réglages indépendants du modèle et de la partition affichés."""

    def __init__(self, chemin: Path):
        """Lire le TOML sans lancer de création, même après un entraînement."""
        config = charger_config(chemin)
        exp = config["experience"]
        self.jeu = exp["jeu"]
        self.racine = chemin.resolve().parent / exp["dossier_resultats"]
        self.dossier = dossier_dataset(config, chemin)
        self.device = choisir_device(config["entrainement"]["device"])
        self.taille = config["autoencodeur"]["batch_size"]
        if type(self.taille) is not int or self.taille <= 0:
            raise ValueError("batch_size doit être un entier positif")
        self.fps = config.get("jeux", {}).get(self.jeu, {}).get("fps", 10)
        base = self.racine / self.jeu / "autoencodeurs"
        fichiers = sorted(base.glob("*/poids.pt"), key=lambda p: p.stat().st_mtime_ns,
                          reverse=True)
        self.noms = [p.parent.name for p in fichiers]
        if not self.noms:
            raise FileNotFoundError(f"Aucun AE dans {base}. Lancer scripts.entrainer.")
        nom = config["autoencodeur"]["nom"]
        self.nom = self.noms[0] if nom == "_defaut" else nom

    def ouvrir(self, nom: str, split: str):
        """Vérifier la compatibilité des images avant de remplacer la vue active."""
        if split not in PARTITIONS:
            raise ValueError(f"Partition inconnue : {split}")
        donnees = DatasetEpisodes(self.dossier, split)
        if not len(donnees):
            raise ValueError(f"Partition vide : {split}")
        modele = charger_autoencodeur(self.jeu, nom, self.device, racine=self.racine)
        dossier = self.racine / self.jeu / "autoencodeurs" / nom
        meta = json.loads((dossier / "metadonnees.json").read_text(encoding="utf-8"))
        if (donnees.jeu != self.jeu or donnees.forme_image != modele.forme_image
                or donnees.longueur_historique != meta["longueur_historique"]
                or donnees.pixel_min != meta["pixel_min"]
                or donnees.pixel_max != meta["pixel_max"]):
            raise ValueError("Modèle incompatible avec le dataset sélectionné")
        if donnees.forme_image[0] not in (1, 3):
            raise ValueError("La visionneuse accepte un ou trois canaux")
        return modele, donnees


@torch.inference_mode()
def reconstruire(modele, donnees: DatasetEpisodes, numero: int, taille: int):
    """Garder chaque sortie dans sa fenêtre, même si deux entrées se recouvrent."""
    if not 1 <= numero <= len(donnees.episodes):
        raise ValueError(f"Épisode attendu entre 1 et {len(donnees.episodes)}")
    if not donnees.episodes[numero - 1]["transitions"]:
        raise ValueError("Épisode sans transition")
    images = donnees.historiques_episode(numero - 1)
    sorties = torch.empty_like(images, memory_format=torch.contiguous_format)
    device = next(modele.parameters()).device
    for debut in range(0, len(images), taille):
        lot = images[debut:debut + taille].to(device)
        sorties[debut:debut + taille].copy_(modele(lot))
    return images, sorties


def colorer_erreurs(original, prediction, mode, gain=1, binaire=False):
    """Calculer la MAE sur les canaux bruts avant tout traitement visuel."""
    rendu = (prediction >= 0.5).float() if binaire else prediction.clamp(0, 1)
    if mode == "Brut":
        return rendu
    erreur = (prediction - original).abs().mean(dim=1, keepdim=True)
    alpha = (erreur * gain).clamp(0, 1)
    rouge = prediction.new_tensor([1, 100 / 255, 100 / 255]).view(1, 3, 1, 1)
    if mode == "Carte":
        return rouge * alpha
    return rendu * (1 - alpha) + rouge * alpha
