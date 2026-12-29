"""Dynamique à couches linéaires configurables."""

import torch
from torch import Tensor, nn

from ..activations import couches_dropout, creer_activation, lire_dropout
from .base import Dynamique


class MLP(Dynamique):
    """Concaténer les latents dans l'ordre temporel puis la commande courante."""

    def __init__(
        self, dimension_latente: int, longueur_historique: int,
        nombre_commandes: int, encodage: str, config: dict,
    ):
        """Construire le réseau à partir de la section dynamique du TOML."""
        super().__init__(
            dimension_latente, longueur_historique, nombre_commandes, encodage
        )
        if config.get("architecture") != "mlp":
            raise ValueError("dynamique.architecture doit valoir mlp")
        mlp = config.get("mlp")
        if not isinstance(mlp, dict):
            raise ValueError("Section dynamique.mlp attendue")
        dimensions = mlp.get("dimensions_cachees")
        activations = mlp.get("activation")
        if not isinstance(dimensions, list) or not isinstance(activations, list):
            raise ValueError("dimensions_cachees et activation doivent être des listes")
        if len(dimensions) != len(activations):
            raise ValueError("dynamique.mlp attend deux listes de même longueur")

        dropout = lire_dropout(mlp, len(dimensions), "dynamique.mlp")
        self.forme_latents = (dimension_latente,)
        if encodage == "separe":
            self.forme_latents = (longueur_historique, dimension_latente)
        entree = nombre_commandes + torch.Size(self.forme_latents).numel()
        couches = []
        for i, (taille, nom, p) in enumerate(
            zip(dimensions, activations, dropout), 1
        ):
            contexte = f"dynamique.mlp, couche {i}"
            if type(taille) is not int or taille < 1:
                raise ValueError(f"{contexte} : entier positif attendu")
            couches.extend([nn.Linear(entree, taille), creer_activation(nom, contexte)])
            couches.extend(couches_dropout(p, nn.Dropout))
            entree = taille
        couches.append(nn.Linear(entree, dimension_latente))
        couches.append(creer_activation(
            mlp.get("activation_sortie", "identity"), "dynamique.mlp.activation_sortie"
        ))
        self.reseau = nn.Sequential(*couches)

    def forward(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Conserver l'axe du batch et prédire directement le prochain latent."""
        if latents.shape[1:] != self.forme_latents:
            raise ValueError(f"Latents attendus par exemple : {self.forme_latents}")
        if commandes.shape != (latents.shape[0], self.nombre_commandes):
            raise ValueError("Taille du batch ou nombre de commandes incompatible")
        return self.reseau(torch.cat((latents.flatten(1), commandes), dim=1))
