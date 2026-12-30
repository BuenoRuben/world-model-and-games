"""Réseaux récurrents : la mémoire résume toutes les touches passées."""

from torch import Tensor, nn

from utils.sequence import ModeleSequence


class RNN(ModeleSequence):
    """Recalculer toute la mémoire à chaque touche, avec une tanh."""

    couche = nn.RNN

    def __init__(self, *arguments, **parametres):
        """Ajouter la couche récurrente de PyTorch à la base commune."""
        super().__init__(*arguments, **parametres)
        self.recurrence = self.couche(
            self.nombre_commandes, self.dimension_memoire, batch_first=True
        )

    def avancer(self, memoire: Tensor, commandes: Tensor) -> Tensor:
        """Traiter toute la suite en un appel, plus rapide qu'une boucle Python."""
        # PyTorch attend un axe de plus, pour les couches empilées.
        return self.recurrence(commandes, memoire[None].contiguous())[0]


class GRU(RNN):
    """Comme RNN, avec des portes qui peuvent recopier la mémoire précédente."""

    couche = nn.GRU
