"""Créer l'optimiseur et le scheduler choisis dans une section du TOML."""

import torch
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from utils.custom import charger_fonction

OPTIMISEURS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW,
               "sgd": torch.optim.SGD}


def _construire(fabrique, cle: str, reglages: dict, *arguments, **fixes):
    """Transmettre les paramètres du TOML et nommer la clé en cas de refus."""
    parametres = reglages.get(f"{cle}_params", {})
    if not isinstance(parametres, dict):
        raise ValueError(f"{cle}_params doit être une table : {parametres!r}")
    if "lr" in parametres:
        raise ValueError(f"{cle}_params : régler learning_rate au lieu de lr")
    try:
        return fabrique(*arguments, **fixes, **parametres)
    except (TypeError, ValueError) as erreur:
        raise ValueError(f"{cle}_params refusés : {erreur}") from erreur


def creer_optimiseur(reglages: dict, groupes: list[dict]) -> torch.optim.Optimizer:
    """Accepter un nom court ou le chemin d'une classe, comme torch.optim.RMSprop."""
    nom = reglages["optimizer"]
    fabrique = OPTIMISEURS.get(nom) if isinstance(nom, str) else None
    return _construire(fabrique or charger_fonction(nom), "optimizer", reglages,
                       groupes, lr=reglages["learning_rate"])


def creer_scheduler(
    reglages: dict, optimizer: torch.optim.Optimizer,
) -> LRScheduler | None:
    """Créer le scheduler dont le chemin est donné, avancé une fois par époque."""
    chemin = reglages.get("lr_scheduler", "aucun")
    if chemin == "aucun":
        return None
    scheduler = _construire(
        charger_fonction(chemin), "lr_scheduler", reglages, optimizer
    )
    if isinstance(scheduler, ReduceLROnPlateau):
        raise ValueError("lr_scheduler : ReduceLROnPlateau n'est pas pris en charge")
    return scheduler


def verifier_optimisation(reglages: dict) -> None:
    """Essayer les réglages sur un poids fictif, avant tout entraînement."""
    poids = torch.nn.Parameter(torch.zeros(1))
    creer_scheduler(reglages, creer_optimiseur(reglages, [{"params": [poids]}]))
