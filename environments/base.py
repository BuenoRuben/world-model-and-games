"""Interface des jeux observés à travers leurs images et les touches pressées."""

from abc import ABC, abstractmethod

from torch import Tensor


class EnvironnementBase(ABC):
    """Un pas correspond à une image, indépendamment de la cadence d'affichage."""

    largeur: int
    hauteur: int
    canaux: int
    pixel_min: int
    pixel_max: int
    longueur_historique_recommandee: int

    def __init__(self, longueur_historique: int):
        """Conserver la longueur choisie pour le modèle dans la configuration."""
        self.longueur_historique = longueur_historique

    @abstractmethod
    def reinitialiser(self, graine: int = 42) -> Tensor:
        """Initialiser la partie et renvoyer H copies de son image de départ."""

    def _historique_initial(self) -> Tensor:
        """Copier le rendu initial sans simuler de commande ni avancer le jeu."""
        return self.rendre().unsqueeze(0).repeat(self.longueur_historique, 1, 1, 1)

    @abstractmethod
    def avancer(self, touches: list[str]) -> tuple[Tensor, bool]:
        """Avancer avec les touches pressées et renvoyer l'image et la fin du match."""

    @abstractmethod
    def rendre(self) -> Tensor:
        """Renvoyer l'image complète en uint8 (canaux, hauteur, largeur)."""

    @abstractmethod
    def encoder_entrees(self, touches: list[str]) -> Tensor:
        """Convertir les touches en entrée du modèle selon les conventions du jeu."""
