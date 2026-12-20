"""Échanges indépendants du jeu, avec pixels en ordre ligne par ligne."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Sequence:
    """Chaque commande fait passer de l'image de même indice à la suivante."""

    width: int
    height: int
    frames: tuple[bytes, ...]
    actions: tuple[tuple[str, ...], ...]
    channels: int = 1

    def __post_init__(self):
        """Refuser les séquences incomplètes ou de forme variable."""
        shape = (self.width, self.height, self.channels)
        if any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("Dimensions invalides")
        size = self.width * self.height * self.channels
        if len(self.frames) != len(self.actions) + 1:
            raise ValueError("Il faut une image de plus que de commandes")
        if any(not isinstance(f, bytes) or len(f) != size for f in self.frames):
            raise ValueError("Taille d'image incorrecte")
        for action in self.actions:
            if (not isinstance(action, tuple) or not action
                    or len(action) != len(self.actions[0])
                    or not all(isinstance(a, str) and a for a in action)):
                raise ValueError("Commande invalide")

    def transitions(self):
        """Parcourir les triplets image, commande, image suivante."""
        return zip(self.frames[:-1], self.actions, self.frames[1:], strict=True)
