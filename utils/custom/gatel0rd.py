"""Dynamique inspirée de GateL0RD : une mémoire qui change rarement.

Gumbsch, Butz et Martius, 2021 : https://arxiv.org/abs/2110.15949
"""

import math

import torch
from torch import Tensor, nn

from models.dynamiques import DynamiqueSequentielle


class GateL0RD(DynamiqueSequentielle):
    """Recopier chaque valeur de la mémoire tant que sa porte est fermée.

    À chaque élément x lu, avec la mémoire h :

        porte    = max(0, tanh(g(x, h)))             exactement 0 si elle est fermée
        h        = porte * tanh(r(x, h)) + (1 - porte) * h
        sortie   = tanh(p(x, h)) * sigmoid(o(x, h))

    La sortie lit aussi x : une porte fermée empêche l'image et la touche d'entrer dans
    la mémoire. `[losses.portes]` pénalise la part de portes ouvertes.
    """

    a_des_portes = True

    def __init__(self, *arguments, bruit_portes: float = 0.1, **parametres):
        """Créer les réseaux g, r, p et o, d'une couche chacun.

        `bruit_portes` est l'écart-type du bruit ajouté avant l'ouverture, pendant
        l'entraînement seulement : une porte à peine ouverte ou fermée peut changer.
        """
        super().__init__(*arguments, **parametres)
        if (type(bruit_portes) not in (int, float) or not math.isfinite(bruit_portes)
                or bruit_portes < 0):
            raise ValueError("bruit_portes doit être fini, positif ou nul")
        self.bruit_portes = bruit_portes
        reunis = self.dimension + self.memoire
        self.porte = nn.Linear(reunis, self.memoire)
        self.candidat = nn.Linear(reunis, self.memoire)
        self.contenu = nn.Linear(reunis, self.dimension)
        self.filtre = nn.Linear(reunis, self.dimension)
        # La sortie de la cellule a `dimension` valeurs, même avec une petite mémoire.
        self.sortie = nn.Linear(self.dimension, self.dimension_latente)

    def _lire(self, sequence: Tensor,
              memoire: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Mettre la mémoire à jour élément par élément et noter les ouvertures."""
        if memoire is None:
            h = sequence.new_zeros(len(sequence), self.memoire)
        else:
            h = memoire[:, 0]
        etats, ouvertures = [], []
        for x in sequence.unbind(1):
            entree = torch.cat((x, h), dim=1)
            ouverture = self.porte(entree)
            if self.training and self.bruit_portes:
                bruit = torch.randn_like(ouverture)
                ouverture = ouverture + self.bruit_portes * bruit
            porte = ouverture.tanh().clamp(min=0)
            h = porte * self.candidat(entree).tanh() + (1 - porte) * h
            etats.append(h)
            # Compter 1 par porte ouverte. Le gradient est celui de la porte, car
            # celui d'un compte est nul partout.
            ouvertures.append(porte + (porte.ceil() - porte).detach())
        self.ouvertures = torch.stack(ouvertures, dim=1)
        return torch.stack(etats, dim=1), h[:, None]

    def _sortir(self, etat: Tensor, element: Tensor) -> Tensor:
        """Prédire à partir de la mémoire et de l'élément qui vient d'être lu."""
        entree = torch.cat((element, etat), dim=1)
        return self.sortie(self.contenu(entree).tanh() * self.filtre(entree).sigmoid())
