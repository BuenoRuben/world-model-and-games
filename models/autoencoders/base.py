"""Contrat commun aux architectures de reconstruction."""

from abc import ABC, abstractmethod

from torch import Tensor, nn


class Auto_Encoder(nn.Module, ABC):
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

    @abstractmethod
    def encoder(self, images: Tensor) -> Tensor:
        """Encoder les images normalisées dans l’espace latent."""

    @abstractmethod
    def decoder(self, latents: Tensor) -> Tensor:
        """Produire les logits des images à partir des vecteurs latents."""

    def forward(self, images: Tensor) -> Tensor:
        """Fournir les logits pour la BCE, sans appliquer deux fois la sigmoid."""
        return self.decoder(self.encoder(images))

    def reconstruire(self, images: Tensor) -> Tensor:
        """Restituer les intensités entre 0 et 1 pour la MSE ou l’affichage."""
        return self(images).sigmoid()
