"""Architectures de prédiction du prochain latent."""

from utils.custom import charger_fonction

from .base import Dynamique
from .mlp import MLP
from .sequentielle import DynamiqueSequentielle

__all__ = ["MLP", "Dynamique", "DynamiqueSequentielle", "construire_dynamique",
           "exiger_mlp"]


def construire_dynamique(
    dimension_latente: int, longueur_historique: int, nombre_commandes: int,
    encodage: str, config: dict,
) -> Dynamique:
    """Construire l'architecture de la section [dynamique] : mlp ou une classe."""
    dimensions = dimension_latente, longueur_historique, nombre_commandes, encodage
    chemin = config.get("architecture")
    if chemin == "mlp":
        return MLP(*dimensions, config)
    if not isinstance(chemin, str) or "." not in chemin:
        raise ValueError("dynamique.architecture doit valoir mlp ou le chemin d'une "
                         f"classe, comme utils.custom.rnn.GRU : {chemin!r}")
    classe = charger_fonction(chemin)
    if not isinstance(classe, type) or not issubclass(classe, Dynamique):
        raise ValueError(f"dynamique.architecture : {chemin} doit hériter de Dynamique")
    parametres = config.get("architecture_params", {})
    if not isinstance(parametres, dict):
        raise ValueError("dynamique.architecture_params doit être une table : "
                         f"{parametres!r}")
    try:
        return classe(*dimensions, config.get("predict_delta", False), **parametres)
    except (TypeError, ValueError) as erreur:
        raise ValueError(f"dynamique.architecture {chemin} refusée : {erreur}"
                         ) from erreur


def exiger_mlp(dynamique: Dynamique, usage: str) -> None:
    """Refuser une autre architecture là où le code est prévu pour le MLP."""
    if not isinstance(dynamique, MLP):
        classe = type(dynamique)
        raise ValueError(f'{usage} exige dynamique.architecture = "mlp", ici '
                         f"{classe.__module__}.{classe.__qualname__}")
