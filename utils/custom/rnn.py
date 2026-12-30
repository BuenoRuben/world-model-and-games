"""Dynamiques récurrentes : la mémoire avance d'un élément à la fois."""

from torch import Tensor, nn

from models.dynamiques import DynamiqueSequentielle


class RNN(DynamiqueSequentielle):
    """Recalculer toute la mémoire à chaque élément, avec une tanh."""

    reseau = nn.RNN

    def __init__(self, *arguments, couches: int = 1, **parametres):
        """Empiler `couches` couches récurrentes, dont la mémoire part de zéro."""
        super().__init__(*arguments, **parametres)
        if type(couches) is not int or couches < 1:
            raise ValueError("couches doit être un entier positif")
        self.recurrence = self.reseau(
            self.dimension, self.memoire, couches, batch_first=True
        )

    def _lire(self, sequence: Tensor) -> Tensor:
        """Garder la mémoire de la dernière couche après chaque élément."""
        return self.recurrence(sequence)[0]


class GRU(RNN):
    """Comme RNN, avec des portes qui choisissent quoi garder ou oublier."""

    reseau = nn.GRU
