"""Dynamique qui lit les latents dans l'ordre, puis la touche."""

from abc import abstractmethod

import torch
from torch import Tensor, nn

from ..activations import creer_activation
from .base import Dynamique


class DynamiqueSequentielle(Dynamique):
    """Donner à un modèle de séquence un élément par image, puis la commande.

    Avec un historique de H images, la séquence compte H + 1 éléments de même taille.
    Une architecture code seulement `_lire`. Rien n'est gardé d'une prédiction à la
    suivante : l'historique contient tout ce que le modèle connaît du passé.

    `memoire` fixe la taille de chaque mémoire renvoyée par `_lire`, `dimension` par
    défaut. Avec une petite mémoire, deux couches cachées de taille `dimension` font le
    reste du calcul : une avant la lecture et une après. Une mémoire de 2 se
    dessine dans un plan.

    `activation_sortie` s'applique à la toute fin, comme pour le MLP. Avec
    `predict_delta`, elle agit donc sur le changement, avant l'addition.
    """

    # Faux si l'architecture relit tout au lieu de résumer ce qu'elle a lu.
    a_une_memoire = True

    def __init__(self, dimension_latente: int, longueur_historique: int,
                 nombre_commandes: int, encodage: str, predict_delta: bool = False, *,
                 dimension: int = 64, memoire: int | None = None,
                 activation_sortie: str = "identity"):
        """Projeter latents et commande vers `dimension`, puis revenir au latent."""
        super().__init__(dimension_latente, longueur_historique, nombre_commandes,
                         encodage, predict_delta)
        if encodage != "separe":
            raise ValueError('Une dynamique séquentielle exige autoencodeur.encodage = '
                             '"separe", soit un latent par image')
        for nom, valeur in (("dimension", dimension), ("memoire", memoire)):
            if nom == "memoire" and valeur is None:
                continue
            if type(valeur) is not int or valeur < 1:
                raise ValueError(f"{nom} doit être un entier positif")
        self.dimension = dimension
        self.memoire = dimension if memoire is None else memoire
        self.entree_latents = nn.Linear(dimension_latente, dimension)
        self.entree_commande = nn.Linear(nombre_commandes, dimension)
        # Deux projections linéaires de suite n'en valent qu'une : sans ReLU,
        # `dimension` n'apporterait rien autour d'une petite mémoire.
        self.activation = nn.Identity() if memoire is None else nn.ReLU()
        self.sortie = nn.Linear(dimension, dimension_latente)
        if memoire is not None:
            self.sortie = nn.Sequential(
                nn.Linear(memoire, dimension), nn.ReLU(),
                nn.Linear(dimension, dimension_latente),
            )
        self.activation_sortie = creer_activation(
            activation_sortie, "activation_sortie"
        )

    @abstractmethod
    def _lire(self, sequence: Tensor) -> Tensor:
        """Donner l'état, ou la mémoire, après chaque élément.

        L'entrée a la forme (B, N, dimension) et la sortie (B, N, memoire). Une
        sortie ne doit dépendre que des éléments déjà lus.
        """

    def _calculer(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Ranger les images de la plus ancienne à la plus récente, puis la commande."""
        sequence = torch.cat((
            self.entree_latents(latents), self.entree_commande(commandes)[:, None],
        ), dim=1)
        derniere = self._lire(self.activation(sequence))[:, -1]
        return self.activation_sortie(self.sortie(derniere))

    def latents_visibles(self, latents: Tensor) -> Tensor:
        """Donner un point par image de l'historique."""
        return latents

    def memoires(self, latents: Tensor) -> Tensor:
        """Donner la mémoire après chaque image, avant de lire la touche."""
        return self._lire(self.activation(self.entree_latents(latents)))
