"""Interface commune aux modèles de dynamique."""

from abc import ABC, abstractmethod

from torch import Tensor

from ..base import Modele


class Dynamique(Modele, ABC):
    """Prédire un vecteur latent par historique et commande courante."""

    def __init__(
        self, dimension_latente: int, longueur_historique: int,
        nombre_commandes: int, encodage: str,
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
        self.dimension_latente = dimension_latente
        self.longueur_historique = longueur_historique
        self.nombre_commandes = nombre_commandes
        self.encodage = encodage

    @abstractmethod
    def forward(self, latents: Tensor, commandes: Tensor) -> Tensor:
        """Transformer les latents et commandes d'un batch en vecteurs (B, D)."""
