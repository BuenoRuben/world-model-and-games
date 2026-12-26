"""Architectures de prédiction du prochain latent."""

from .base import Dynamique
from .mlp import MLP

__all__ = ["Dynamique", "MLP"]
