"""Dynamiques récurrentes : la mémoire avance d'un élément à la fois."""

from torch import Tensor, nn

from models.dynamiques import DynamiqueSequentielle


class RNN(DynamiqueSequentielle):
    """Recalculer toute la mémoire à chaque élément, avec une tanh."""

    reseau = nn.RNN

    def __init__(self, *arguments, couches: int = 1, **parametres):
        """Empiler `couches` couches récurrentes, avec une mémoire par couche."""
        if type(couches) is not int or couches < 1:
            raise ValueError("couches doit être un entier positif")
        self.couches_memoire = couches
        super().__init__(*arguments, **parametres)
        self.recurrence = self.reseau(
            self.dimension, self.memoire, couches, batch_first=True
        )

    def _lire(self, sequence: Tensor,
              memoire: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Donner la mémoire de la dernière couche, puis garder celle de toutes."""
        if memoire is not None:
            # PyTorch place l'axe des couches avant celui du batch.
            memoire = memoire.transpose(0, 1).contiguous()
        etats, memoire = self.recurrence(sequence, memoire)
        return etats, memoire.transpose(0, 1)


class GRU(RNN):
    """Comme RNN, avec des portes qui choisissent quoi garder ou oublier."""

    reseau = nn.GRU
