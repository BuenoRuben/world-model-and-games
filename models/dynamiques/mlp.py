"""Dynamique à couches linéaires configurables."""

import torch
from torch import Tensor

from ..denses import reseau_dense
from .base import Dynamique


class MLP(Dynamique):
    """Concaténer les latents dans l'ordre temporel puis la commande courante."""

    def __init__(
        self, dimension_latente: int, longueur_historique: int,
        nombre_commandes: int, encodage: str, config: dict,
    ):
        """Construire le réseau à partir de la section dynamique du TOML."""
        super().__init__(
            dimension_latente, longueur_historique, nombre_commandes, encodage,
            config.get("predict_delta", False),
        )
        if config.get("architecture") != "mlp":
            raise ValueError("dynamique.architecture doit valoir mlp")
        self.reseau = reseau_dense(
            nombre_commandes + torch.Size(self.forme_latents).numel(),
            dimension_latente, config.get("mlp"), "dynamique.mlp",
        )

    def _calculer(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Conserver l'axe du batch et réunir latents et commande."""
        return self.reseau(torch.cat((latents.flatten(1), commandes), dim=1))
