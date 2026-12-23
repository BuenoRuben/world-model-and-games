"""Reconstruire un AE nommé indépendamment du dataset et du TOML courant."""

import json
import tomllib
from pathlib import Path

import torch

from models.sauvegarde import restaurer_poids
from utils.config import CONFIG_DEFAUT
from utils.experience import verifier_nom
from utils.formats import config_ancienne

from .convolutif import AutoencodeurConvolutif


def dossier_autoencodeur(jeu: str, nom: str, racine: Path) -> Path:
    """Chercher le nom exact, sans réservation de dossier ni suffixe implicite."""
    verifier_nom(jeu)
    verifier_nom(nom)
    if nom == "_defaut":
        raise ValueError("Le chargement exige le nom exact de l’autoencodeur")
    dossier = racine / jeu / "autoencodeurs" / nom
    if not dossier.is_dir():
        raise FileNotFoundError(f"Autoencodeur introuvable : {dossier}")
    return dossier


def charger_autoencodeur(
    jeu: str, nom: str, device: str | torch.device = "cpu", *,
    racine: Path = CONFIG_DEFAUT.parent / "results",
) -> AutoencodeurConvolutif:
    """Reconstruire les couches archivées avec les dimensions effectives du dataset."""
    dossier = dossier_autoencodeur(jeu, nom, racine)
    with (dossier / "pipeline.toml").open("rb") as fichier:
        config = config_ancienne(tomllib.load(fichier))
    meta = json.loads((dossier / "metadonnees.json").read_text(encoding="utf-8"))
    if meta.get("version_modele") != 1 or "meilleure_epoque" not in meta:
        raise ValueError(f"Sauvegarde incomplète ou incompatible : {dossier}")
    if meta["jeu"] != jeu or config["experience"]["jeu"] != jeu:
        raise ValueError("Jeu incompatible avec le modèle sauvegardé")
    modele = AutoencodeurConvolutif(
        tuple(meta["forme_image"]), config["autoencodeur"],
        longueur_historique=meta["longueur_historique"],
    )
    restaurer_poids(modele, dossier)
    modele.to(device)
    modele.fige = True
    return modele
