"""Activations et dropout partagés entre les architectures."""

from torch import nn


def creer_activation(nom: str, contexte: str) -> nn.Module:
    """Créer une activation et situer les erreurs dans la configuration."""
    activations = {
        "relu": nn.ReLU, "sigmoid": nn.Sigmoid, "identity": nn.Identity,
        "tanh": nn.Tanh, "leaky_relu": nn.LeakyReLU, "gelu": nn.GELU,
    }
    if not isinstance(nom, str) or nom not in activations:
        raise ValueError(f"{contexte} : activation inconnue {nom!r}")
    return activations[nom]()


def lire_dropout(config: dict, nombre: int, contexte: str) -> list[float]:
    """Lire une probabilité par couche, toutes à 0 si la liste est absente."""
    dropout = config.get("dropout", [0] * nombre)
    if not isinstance(dropout, list) or len(dropout) != nombre:
        raise ValueError(f"{contexte}.dropout attend une liste de {nombre} valeurs")
    if any(type(p) not in (int, float) or not 0 <= p < 1 for p in dropout):
        raise ValueError(f"{contexte}.dropout : 0 <= p < 1 attendu")
    return dropout


def couches_dropout(p: float, module: type[nn.Module]) -> list[nn.Module]:
    """N'ajouter aucune couche à 0.

    Une couche de plus décalerait les noms des poids suivants et empêcherait de
    recharger les modèles déjà sauvegardés.
    """
    return [module(p)] if p else []
