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
                 longueur_contexte: int | None = None,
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
        conjoint = self.encodage == "conjoint"
        self.garde_contexte = longueur_contexte is not None or conjoint
        if longueur_contexte is None:
            longueur_contexte = 1 if conjoint else self.longueur_historique
        if type(longueur_contexte) is not int or longueur_contexte < 1:
            raise ValueError("longueur_contexte doit être un entier positif")
        self.longueur_contexte = longueur_contexte
        # Sans repère de position, l'attention ignorerait l'ordre des images.
        self.positions = nn.Parameter(
            0.02 * torch.randn(self.longueur_contexte, dimension)
        )
        bloc = nn.TransformerEncoderLayer(
            dimension, tetes, cachees, dropout=0.0, batch_first=True, norm_first=True,
        )
        self.attention = nn.TransformerEncoder(
            bloc, couches, enable_nested_tensor=False
        )

    def _suivre(self, latents, commandes, memoire):
        """Conserver les couples projetés, sans réintroduire les fenêtres déjà lues."""
        if not self.garde_contexte:
            return super()._suivre(latents, commandes, memoire)
        visibles = self.latents_visibles(latents)
        if memoire is None:
            contexte = self._sequence(visibles[:, -self.longueur_contexte:], commandes)
        else:
            courant = self._sequence(visibles[:, -1:], commandes)
            contexte = torch.cat((memoire, courant), dim=1)[:, -self.longueur_contexte:]
        etats, _ = self._lire(contexte)
        sortie = self._sortir(etats[:, -1], contexte[:, -1])
        return self.activation_sortie(sortie), contexte

    def _lire(self, sequence: Tensor, memoire: None = None) -> tuple[Tensor, None]:
        """Laisser chaque élément regarder lui-même et ceux d'avant."""
        nombre = sequence.shape[1]
        # Vrai interdit de regarder : ici, tout ce qui vient après.
        masque = torch.ones(
            nombre, nombre, dtype=torch.bool, device=sequence.device
        ).triu(1)
        return self.attention(sequence + self.positions[:nombre], mask=masque), None
