"""Interface commune aux modèles de dynamique."""

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from ..base import Modele


class Dynamique(Modele, ABC):
    """Prédire un vecteur latent par historique et commande courante.

    Chaque architecture code `_calculer` et `latents_visibles`. Avec `predict_delta`, la
    sortie de `_calculer` est un changement, ajouté ici au latent courant : celui de la
    fenêtre en conjoint, celui de la dernière image en séparé.

    `avancer` enchaîne les pas d'une partie. Une architecture qui garde une mémoire
    d'un pas à l'autre redéfinit `avancer`, les autres n'ont rien à faire.
    """

    # Vrai si l'architecture range dans `ouvertures` les portes de sa dernière lecture,
    # 1 si elles sont ouvertes et 0 sinon, pour la loss `losses.portes`.
    a_des_portes = False

    def __init__(
        self, dimension_latente: int, longueur_historique: int,
        nombre_commandes: int, encodage: str, predict_delta: bool = False,
    ):
        """Décrire les entrées de la dynamique indépendamment du réseau choisi."""
        super().__init__()
        for nom, valeur in (
            ("dimension_latente", dimension_latente),
            ("longueur_historique", longueur_historique),
            ("nombre_commandes", nombre_commandes),
        ):
            if type(valeur) is not int or valeur < 1:
                raise ValueError(f"{nom} doit être un entier positif")
        if encodage not in ("conjoint", "separe"):
            raise ValueError("encodage doit valoir conjoint ou separe")
        if type(predict_delta) is not bool:
            raise ValueError("dynamique.predict_delta doit être true ou false")
        self.dimension_latente = dimension_latente
        self.longueur_historique = longueur_historique
        self.nombre_commandes = nombre_commandes
        self.encodage = encodage
        self.predict_delta = predict_delta
        self.configurer_normalisation("none")
        self.forme_latents = (dimension_latente,)
        if encodage == "separe":
            self.forme_latents = (longueur_historique, dimension_latente)

    moyenne_latents: Tensor | None
    ecart_latents: Tensor | None

    def configurer_normalisation(self, mode: str) -> None:
        """Sauvegarder les statistiques avec les poids uniquement en mode standard."""
        if mode not in ("none", "standard"):
            raise ValueError("dynamique.normalisation_latents attend none ou standard")
        actif = mode == "standard"
        self.register_buffer("moyenne_latents",
                             torch.zeros(self.dimension_latente) if actif else None)
        self.register_buffer("ecart_latents",
                             torch.ones(self.dimension_latente) if actif else None)

    def _normaliser(self, latents: Tensor) -> Tensor:
        """Standardiser chaque coordonnée à l'entrée de la dynamique."""
        if self.moyenne_latents is None:
            return latents
        return (latents - self.moyenne_latents) / self.ecart_latents

    def forward(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Prédire un seul pas, sans mémoire des pas d'avant : vecteurs (B, D).

        À l'entraînement, le changement s'ajoute au latent bruité reçu. Pour tomber
        juste, le réseau doit donc aussi corriger ce bruit.
        """
        self._verifier(latents, commandes)
        sortie = self._calculer(self._normaliser(latents), commandes)
        return self._ajouter(latents, sortie)

    def avancer(self, latents: Tensor, commandes: Tensor,
                memoire: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Prédire un pas et donner la mémoire à fournir au suivant, ici aucune.

        La mémoire vaut None au départ. Son premier axe est celui du batch. L'appelant
        la garde : le réseau peut ainsi suivre plusieurs parties sans les mélanger.
        """
        return self(latents, commandes), None

    def _verifier(self, latents: Tensor, commandes: Tensor) -> None:
        """Refuser des entrées qui n'ont pas la forme attendue."""
        if latents.shape[1:] != self.forme_latents:
            raise ValueError(f"Latents attendus par exemple : {self.forme_latents}")
        if commandes.shape != (latents.shape[0], self.nombre_commandes):
            raise ValueError("Taille du batch ou nombre de commandes incompatible")

    def _ajouter(self, latents: Tensor, sortie: Tensor) -> Tensor:
        """Ajouter la sortie au latent courant si c'est un changement."""
        if self.moyenne_latents is not None:
            sortie = sortie * self.ecart_latents
            if not self.predict_delta:
                sortie = sortie + self.moyenne_latents
        if not self.predict_delta:
            return sortie
        return sortie + (latents if self.encodage == "conjoint" else latents[:, -1])

    @abstractmethod
    def _calculer(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Donner la sortie brute du réseau : le prochain latent ou son changement."""

    @abstractmethod
    def latents_visibles(self, latents: Tensor) -> Tensor:
        """Donner les points à dessiner pour ces latents, du plus ancien au plus récent.

        La sortie a la forme (B, points, D). `utils.latent_2d` l'utilise sans connaître
        l'architecture.
        """
