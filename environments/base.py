"""Interface des jeux observés à travers leurs images et les touches pressées."""

from abc import ABC, abstractmethod

from torch import Tensor


class BaseEnvironment(ABC):
    """Un pas correspond à une image, indépendamment de la cadence d'affichage."""

    width: int
    height: int
    channels: int
    pixel_min: int
    pixel_max: int
    recommended_history_length: int

    def __init__(self, history_length: int):
        """Conserver la longueur choisie pour le modèle dans la configuration."""
        self.history_length = history_length

    @abstractmethod
    def reset(self, seed: int = 42) -> Tensor:
        """Initialiser la partie et renvoyer H copies de son image de départ."""

    def _initial_history(self) -> Tensor:
        """Copier le rendu initial sans simuler de commande ni avancer le jeu."""
        return self.render().unsqueeze(0).repeat(self.history_length, 1, 1, 1)

    @abstractmethod
    def step(self, keys: list[str]) -> tuple[Tensor, bool]:
        """Avancer avec les touches pressées et renvoyer l'image et la fin du match."""

    @abstractmethod
    def render(self) -> Tensor:
        """Renvoyer l'image complète en uint8 (canaux, hauteur, largeur)."""

    @abstractmethod
    def encode_inputs(self, keys: list[str]) -> Tensor:
        """Convertir les touches en entrée du modèle selon les conventions du jeu."""
