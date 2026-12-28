"""Lecture des touches, commune aux jeux et à la simulation."""

import pygame


class Clavier:
    """Suivre les touches maintenues d'une image à l'autre."""

    def __init__(self):
        """Commencer sans touche pressée."""
        self.maintenues = set()

    def lire(self, evenements: list[pygame.event.Event]) -> list[str]:
        """Renvoyer les noms triés des touches à appliquer au prochain pas.

        Une pression brève entre deux images dure au moins un pas. Perdre le
        focus relâche toutes les touches.
        """
        presses = set()
        for evenement in evenements:
            if evenement.type == pygame.WINDOWFOCUSLOST:
                self.maintenues.clear()
                presses.clear()
            elif evenement.type == pygame.KEYDOWN:
                self.maintenues.add(evenement.key)
                presses.add(evenement.key)
            elif evenement.type == pygame.KEYUP:
                self.maintenues.discard(evenement.key)
        return sorted(pygame.key.name(touche) for touche in self.maintenues | presses)
