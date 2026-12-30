"""Contrat commun aux architectures de reconstruction."""

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from ..base import Modele


class Auto_Encoder(Modele, ABC):
    """Reconstruire des images normalisées en passant par des vecteurs latents.

    Chaque architecture range ses couches dans `encodeur` et `decodeur`, qui peuvent
    ainsi être figés séparément.
    """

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

    def figer_parties(self, encodeur: bool, decodeur: bool) -> None:
        """Figer ou réactiver l'encodeur et le décodeur séparément."""
        self.fige = encodeur and decodeur
        for partie, figee in ((self.encodeur, encodeur), (self.decodeur, decodeur)):
            partie.requires_grad_(not figee)
            if figee:
                partie.zero_grad(set_to_none=True)
        self.train(self.training)

    def train(self, mode: bool = True) -> "Auto_Encoder":
        """Garder en évaluation une partie figée, donc sans dropout."""
        super().train(mode)
        if mode and not self.fige:
            for partie in (self.encodeur, self.decodeur):
                parametres = list(partie.parameters())
                if parametres and not any(p.requires_grad for p in parametres):
                    partie.eval()
        return self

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
        """Reconstruire les images, depuis un latent bruité en mode entraînement."""
        return self.decoder(self._bruiter(self.encoder(images)))
