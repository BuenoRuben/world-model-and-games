"""Dynamique qui lit les latents dans l'ordre, chacun avec sa touche."""

from abc import abstractmethod

import torch
from torch import Tensor, nn

from ..activations import creer_activation
from .base import Dynamique


class DynamiqueSequentielle(Dynamique):
    """Donner à un modèle de séquence un élément par image ou fenêtre.

    Le latent et la commande sont concaténés, comme pour le MLP. La commande courante
    accompagne la dernière image. Celles des images d'avant ne sont pas dans les
    batchs : elles valent 0, comme si rien n'était appuyé.
    Une architecture code seulement `_lire`.

    Au départ, le modèle lit tout l'historique. Ensuite, avec une mémoire, il ne lit
    que la dernière image et garde sa mémoire d'une prédiction à la suivante. Sans
    mémoire, il relit tout l'historique à chaque fois.

    `memoire` fixe la taille de chaque mémoire renvoyée par `_lire`, `dimension` par
    défaut. Avec une petite mémoire, deux couches cachées de taille `dimension` font le
    reste du calcul : une avant la lecture et une après. Une mémoire de 2 se
    dessine dans un plan.

    `activation_sortie` s'applique à la toute fin, comme pour le MLP. Avec
    `predict_delta`, elle agit donc sur le changement, avant l'addition.
    """

    # Faux si l'architecture relit tout au lieu de résumer ce qu'elle a lu.
    a_une_memoire = True
    garde_contexte = False
    sortie_directe = False

    def __init__(self, dimension_latente: int, longueur_historique: int,
                 nombre_commandes: int, encodage: str, predict_delta: bool = False, *,
                 dimension: int = 64, memoire: int | None = None,
                 initialisation_memoire: str = "zero",
                 activation_sortie: str = "identity"):
        """Projeter latents et commande vers `dimension`, puis revenir au latent."""
        super().__init__(dimension_latente, longueur_historique, nombre_commandes,
                         encodage, predict_delta)
        for nom, valeur in (("dimension", dimension), ("memoire", memoire)):
            if nom == "memoire" and valeur is None:
                continue
            if type(valeur) is not int or valeur < 1:
                raise ValueError(f"{nom} doit être un entier positif")
        self.dimension = dimension
        self.memoire = dimension if memoire is None else memoire
        self.entree = nn.Linear(dimension_latente + nombre_commandes, dimension)
        # Deux projections linéaires de suite n'en valent qu'une : sans ReLU,
        # `dimension` n'apporterait rien autour d'une petite mémoire.
        self.activation = nn.Identity() if memoire is None else nn.ReLU()
        self.sortie = nn.Linear(dimension, dimension_latente)
        if memoire is not None:
            self.sortie = nn.Sequential(
                nn.Linear(memoire, dimension), nn.ReLU(),
                nn.Linear(dimension, dimension_latente),
            )
        self.activation_sortie = creer_activation(
            activation_sortie, "activation_sortie"
        )

        if initialisation_memoire not in ("zero", "mlp"):
            raise ValueError("initialisation_memoire attend zero ou mlp")
        self.initialiseur = None
        if initialisation_memoire == "mlp":
            self.initialiseur = nn.Sequential(
                nn.Linear(dimension_latente, dimension), nn.ReLU(),
                nn.Linear(dimension, self.couches_memoire * self.memoire),
                nn.Unflatten(1, (self.couches_memoire, self.memoire)),
            )

    couches_memoire = 1

    def _initialiser(self, visibles: Tensor) -> Tensor | None:
        """Initialiser toutes les couches depuis le seul latent courant, sans action."""
        return None if self.initialiseur is None else self.initialiseur(visibles[:, -1])

    @abstractmethod
    def _lire(self, sequence: Tensor,
              memoire: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Donner l'état après chaque élément, puis la mémoire à garder.

        L'entrée a la forme (B, N, dimension) et les états (B, N, memoire). Un état
        ne doit dépendre que des éléments déjà lus. La mémoire reçue vaut None au
        départ. Celle à garder a la forme (B, couches, memoire), la dernière couche
        étant celle à dessiner, ou vaut None si `a_une_memoire` est faux.
        """

    def _calculer(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Lire tout l'historique, de la plus ancienne image à la plus récente."""
        return self._suivre(latents, commandes, None)[0]

    def avancer(self, latents: Tensor, commandes: Tensor,
                memoire: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Garder la mémoire d'un pas à l'autre, si l'architecture en a une."""
        if not (self.a_une_memoire or self.garde_contexte):
            return super().avancer(latents, commandes)
        self._verifier(latents, commandes)
        sortie, memoire = self._suivre(self._normaliser(latents), commandes, memoire)
        return self._ajouter(latents, sortie), memoire

    def _suivre(self, latents: Tensor, commandes: Tensor,
                memoire: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """Ne lire que la dernière image si la mémoire contient déjà les autres."""
        latents = self.latents_visibles(latents)
        if memoire is not None:
            latents = latents[:, -1:]
        else:
            memoire = self._initialiser(latents)
        sequence = self._sequence(latents, commandes)
        etats, memoire = self._lire(sequence, memoire)
        etat = etats[:, -1]
        if self.sortie_directe:
            etat = torch.cat((latents[:, -1], commandes, etat), dim=-1)
        sortie = self._sortir(etat, sequence[:, -1])
        return self.activation_sortie(sortie), memoire

    def _sortir(self, etat: Tensor, element: Tensor) -> Tensor:
        """Passer du dernier état au latent, ici sans relire le dernier élément."""
        return self.sortie(etat)

    def _sequence(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Coller la commande au dernier latent, et des zéros aux précédents."""
        touches = nn.functional.pad(commandes[:, None], (0, 0, latents.shape[1] - 1, 0))
        return self.activation(self.entree(torch.cat((latents, touches), dim=-1)))

    def latents_visibles(self, latents: Tensor) -> Tensor:
        """Donner un point par fenêtre en conjoint ou par image en séparé."""
        return latents.reshape(len(latents), -1, self.dimension_latente)

    def memoires(self, latents: Tensor) -> Tensor:
        """Donner la mémoire après chaque image, si aucune touche n'est appuyée."""
        commandes = latents.new_zeros(len(latents), self.nombre_commandes)
        visibles = self.latents_visibles(self._normaliser(latents))
        sequence = self._sequence(visibles, commandes)
        return self._lire(sequence, self._initialiser(visibles))[0]
