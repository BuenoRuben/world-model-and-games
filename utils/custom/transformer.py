"""Dynamique Transformer : relire tout l'historique à chaque prédiction."""

import torch
from torch import Tensor, nn

from models.dynamiques import DynamiqueSequentielle


class Transformer(DynamiqueSequentielle):
    """Choisir par attention quels éléments de l'historique regarder.

    Contrairement à RNN et GRU, aucune mémoire ne résume ce qui a été lu : chaque
    élément reste disponible en entier.
    """

    a_une_memoire = False

    def __init__(self, *arguments, dimension: int = 32, couches: int = 1,
                 tetes: int = 4, cachees: int = 64,
                 activation_sortie: str = "identity"):
        """Empiler `couches` blocs d'attention à `tetes` têtes.

        `cachees` est la taille de la couche cachée placée après chaque attention.
        """
        super().__init__(*arguments, dimension=dimension,
                         activation_sortie=activation_sortie)
        for nom, valeur in (("couches", couches), ("tetes", tetes),
                            ("cachees", cachees)):
            if type(valeur) is not int or valeur < 1:
                raise ValueError(f"{nom} doit être un entier positif")
        if dimension % tetes:
            raise ValueError(f"dimension = {dimension} doit être divisible par "
                             f"tetes = {tetes}")
        # Sans repère de position, l'attention ignorerait l'ordre des images.
        self.positions = nn.Parameter(
            0.02 * torch.randn(self.longueur_historique, dimension)
        )
        bloc = nn.TransformerEncoderLayer(
            dimension, tetes, cachees, dropout=0.0, batch_first=True, norm_first=True,
        )
        self.attention = nn.TransformerEncoder(
            bloc, couches, enable_nested_tensor=False
        )

    def _lire(self, sequence: Tensor, memoire: None = None) -> tuple[Tensor, None]:
        """Laisser chaque élément regarder lui-même et ceux d'avant."""
        nombre = sequence.shape[1]
        # Vrai interdit de regarder : ici, tout ce qui vient après.
        masque = torch.ones(
            nombre, nombre, dtype=torch.bool, device=sequence.device
        ).triu(1)
        return self.attention(sequence + self.positions[:nombre], mask=masque), None
