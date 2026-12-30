"""Sauvegarder les références d'un world model et recharger les modèles.

Un dossier de dynamique contient ses seuls poids. Un dossier de world model
nomme l'AE et la dynamique à assembler, sans dupliquer leurs poids.
"""

import json
import tomllib
from pathlib import Path

import torch

from utils.config import CONFIG_DEFAUT
from utils.experience import verifier_nom
from utils.sequence import ModeleSequence, creer_sequence

from .autoencoders import charger_autoencodeur
from .dynamiques import MLP
from .sauvegarde import restaurer_poids
from .world_model import WorldModel


def _dossier(jeu: str, categorie: str, nom: str, racine: Path) -> Path:
    """Chercher le nom exact, sans créer de dossier."""
    verifier_nom(jeu)
    verifier_nom(nom)
    if nom == "_defaut":
        raise ValueError("Le chargement exige un nom exact")
    dossier = racine / jeu / categorie / nom
    if not dossier.is_dir():
        raise FileNotFoundError(f"Sauvegarde introuvable : {dossier}")
    return dossier


def _lire_archive(dossier: Path, jeu: str) -> tuple[dict, dict]:
    """Lire la configuration et les métadonnées d'un réseau déjà entraîné."""
    with (dossier / "pipeline.toml").open("rb") as fichier:
        config = tomllib.load(fichier)
    meta = json.loads((dossier / "metadonnees.json").read_text(encoding="utf-8"))
    if meta.get("version_modele") != 1 or "meilleure_epoque" not in meta:
        raise ValueError(f"Sauvegarde incomplète ou incompatible : {dossier}")
    if meta["jeu"] != jeu:
        raise ValueError("Jeu incompatible avec le modèle sauvegardé")
    return config, meta


def charger_sequence(
    jeu: str, nom: str, device: str | torch.device = "cpu", *,
    racine: Path = CONFIG_DEFAUT.parent / "results",
) -> tuple[ModeleSequence, dict]:
    """Reconstruire un modèle à mémoire figé et renvoyer ses métadonnées."""
    dossier = _dossier(jeu, "sequences", nom, racine)
    config, meta = _lire_archive(dossier, jeu)
    modele = creer_sequence(
        config["sequence"], tuple(meta["forme_image"]), len(meta["vocabulaire"])
    )
    restaurer_poids(modele, dossier)
    modele.to(device)
    modele.fige = True
    return modele, meta


def charger_dynamique(
    jeu: str, nom: str, device: str | torch.device = "cpu", *,
    racine: Path = CONFIG_DEFAUT.parent / "results",
) -> tuple[MLP, dict]:
    """Reconstruire une dynamique figée et renvoyer ses métadonnées."""
    dossier = _dossier(jeu, "dynamiques", nom, racine)
    config, meta = _lire_archive(dossier, jeu)
    modele = MLP(
        meta["dimension_latente"], meta["longueur_historique"],
        len(meta["vocabulaire"]), meta["encodage"], config["dynamique"],
    )
    restaurer_poids(modele, dossier)
    modele.to(device)
    modele.fige = True
    return modele, meta


def ecrire_world_model(dossier: Path, autoencodeur: str, dynamique: str) -> None:
    """Nommer les deux réseaux à assembler."""
    references = {"autoencodeur": autoencodeur, "dynamique": dynamique}
    (dossier / "modele.json").write_text(
        json.dumps(references, indent=2) + "\n", encoding="utf-8"
    )


def charger_world_model(
    jeu: str, nom: str, device: str | torch.device = "cpu", *,
    racine: Path = CONFIG_DEFAUT.parent / "results",
) -> tuple[WorldModel, dict]:
    """Assembler les réseaux figés et renvoyer les métadonnées de la dynamique."""
    dossier = _dossier(jeu, "world_models", nom, racine)
    references = json.loads((dossier / "modele.json").read_text(encoding="utf-8"))
    autoencodeur = charger_autoencodeur(
        jeu, references["autoencodeur"], device, racine=racine
    )
    dynamique, meta = charger_dynamique(
        jeu, references["dynamique"], device, racine=racine
    )
    modele = WorldModel(autoencodeur, dynamique)
    modele.fige = True
    return modele, meta
