"""Dynamique qui lit les latents dans l'ordre, puis la touche."""

from abc import abstractmethod

import torch
from torch import Tensor, nn

from .base import Dynamique


class DynamiqueSequentielle(Dynamique):
    """Donner à un modèle de séquence un élément par image, puis la commande.

    Avec un historique de H images, la séquence compte H + 1 éléments de même taille.
    Une architecture code seulement `_lire`. Rien n'est gardé d'une prédiction à la
    suivante : l'historique contient tout ce que le modèle connaît du passé.
    """

    def __init__(self, dimension_latente: int, longueur_historique: int,
                 nombre_commandes: int, encodage: str, predict_delta: bool = False, *,
                 dimension: int = 64):
        """Projeter latents et commande vers `dimension`, puis revenir au latent."""
        super().__init__(dimension_latente, longueur_historique, nombre_commandes,
                         encodage, predict_delta)
        if encodage != "separe":
            raise ValueError('Une dynamique séquentielle exige autoencodeur.encodage = '
                             '"separe", soit un latent par image')
        if type(dimension) is not int or dimension < 1:
            raise ValueError("dimension doit être un entier positif")
        self.dimension = dimension
        self.entree_latents = nn.Linear(dimension_latente, dimension)
        self.entree_commande = nn.Linear(nombre_commandes, dimension)
        self.sortie = nn.Linear(dimension, dimension_latente)

    @abstractmethod
    def _lire(self, sequence: Tensor) -> Tensor:
        """Résumer (B, H + 1, dimension) en (B, dimension), la commande en dernier."""

    def _calculer(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Ranger les images de la plus ancienne à la plus récente, puis la commande."""
        sequence = torch.cat((
            self.entree_latents(latents), self.entree_commande(commandes)[:, None],
        ), dim=1)
        return self.sortie(self._lire(sequence))
