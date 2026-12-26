"""Activations partagées entre les architectures."""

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
