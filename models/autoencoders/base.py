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

    @property
    def fige(self) -> bool:
        """Indiquer si tous les paramètres sont exclus du calcul des gradients."""
        return not any(p.requires_grad for p in self.parameters())

    @fige.setter
    def fige(self, valeur: bool) -> None:
        """Geler en évaluation ou réactiver tout le réseau en entraînement."""
        if not isinstance(valeur, bool):
            raise TypeError("fige attend un booléen")
        if valeur:
            # Un optimiseur peut encore appliquer un gradient du batch précédent.
            self.zero_grad(set_to_none=True)
        self.requires_grad_(not valeur)
        self.train(not valeur)

    @abstractmethod
    def encoder(self, images: Tensor) -> Tensor:
        """Encoder les images normalisées dans l’espace latent."""

    @abstractmethod
    def decoder(self, latents: Tensor) -> Tensor:
        """Restituer les images à partir des vecteurs latents."""

    def forward(self, images: Tensor) -> Tensor:
        """Reconstruire les images avec les activations du modèle."""
        return self.decoder(self.encoder(images))
