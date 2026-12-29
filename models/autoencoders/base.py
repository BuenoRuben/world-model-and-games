"""Contrat commun aux architectures de reconstruction."""

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from ..base import Modele


class Auto_Encoder(Modele, ABC):
    """Reconstruire des images normalisées en passant par des vecteurs latents."""

    def __init__(self, forme_image: tuple[int, int, int], dimension_latente: int):
        """Conserver les dimensions du dataset et du vecteur produit par encodage."""
        super().__init__()
        if len(forme_image) != 3 or any(
            type(n) is not int or n < 1 for n in forme_image
        ):
            raise ValueError("forme_image attend trois entiers positifs (C, H, W)")
        if type(dimension_latente) is not int or dimension_latente < 1:
            raise ValueError("dimension_latente doit être un entier positif")
        self.forme_image = tuple(forme_image)
        self.dimension_latente = dimension_latente
        self.forme_entree = self.forme_image

    def _batchs(self, dataset, batch_size, rng=None):
        """L'AE apprend sur les historiques, sans commande ni image future."""
        for historique in dataset.batchs_historiques(batch_size, rng):
            yield (historique,)

    def _comparaisons(self, batch, references):
        """Comparer la reconstruction, l'écran noir et la copie à l'historique."""
        historique, = batch
        comparaisons = {"modele": (self(historique), historique)}
        if references:
            comparaisons["noir"] = (torch.zeros_like(historique), historique)
            comparaisons["copie"] = (historique, historique)
        return comparaisons

    def _perte(self, batch, critere):
        """Reconstruire depuis un latent bruité, pour tolérer de petites erreurs."""
        historique, = batch
        latents = self._bruiter(self.encoder(historique))
        loss = critere(self.decoder(latents), historique)
        return loss, loss, historique.numel()

    @property
    def encodage(self) -> str:
        """Distinguer une image par vecteur d'une fenêtre encodée ensemble."""
        return "separe" if self.forme_entree == self.forme_image else "conjoint"

    @abstractmethod
    def encoder(self, images: Tensor) -> Tensor:
        """Encoder les images normalisées dans l’espace latent."""

    @abstractmethod
    def decoder(self, latents: Tensor) -> Tensor:
        """Restituer les images à partir des vecteurs latents."""

    def forward(self, images: Tensor) -> Tensor:
        """Reconstruire les images avec les activations du modèle."""
        return self.decoder(self.encoder(images))
