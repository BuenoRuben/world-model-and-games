"""Cadence et déplacement dans une suite de pas Pygame."""

import pygame


class Navigation:
    """Partager la saisie des FPS et la barre de progression entre les lecteurs."""

    def __init__(self, largeur: int, haut: int, fps: int):
        """Placer les contrôles par rapport au haut du bandeau."""
        self.fps = fps
        self.ralentir = pygame.Rect(largeur - 200, haut + 44, 36, 34)
        self.accelerer = pygame.Rect(largeur - 56, haut + 44, 36, 34)
        self.encadre_cadence = pygame.Rect(largeur - 158, haut + 44, 96, 34)
        self.saisie: str | None = None
        self.glissement = False
        self.barre_progression = pygame.Rect(22, haut + 16, largeur - 44, 6)

    def changer_cadence(self, evenement: pygame.event.Event) -> bool:
        """Modifier la cadence sans interrompre la lecture ni changer de pas."""
        if evenement.type == pygame.WINDOWFOCUSLOST:
            self.saisie = None
        if self.saisie is not None:
            if evenement.type == pygame.TEXTINPUT:
                for chiffre in evenement.text:
                    if chiffre in "0123456789" and len(self.saisie) < 4:
                        self.saisie += chiffre
                return True
            if evenement.type == pygame.KEYDOWN:
                if evenement.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self._valider_cadence()
                elif evenement.key == pygame.K_ESCAPE:
                    self.saisie = None
                elif evenement.key == pygame.K_BACKSPACE:
                    self.saisie = self.saisie[:-1]
                return True
        if evenement.type != pygame.MOUSEBUTTONDOWN or evenement.button != 1:
            return False
        if self.encadre_cadence.collidepoint(evenement.pos):
            self.saisie = ""
            return True
        self._valider_cadence()
        if self.ralentir.collidepoint(evenement.pos):
            self.fps = max(1, self.fps - 1)
        elif self.accelerer.collidepoint(evenement.pos):
            self.fps += 1
        else:
            return False
        return True

    def _valider_cadence(self) -> None:
        """Conserver la cadence précédente si la saisie est vide ou nulle."""
        if self.saisie:
            self.fps = int(self.saisie) or self.fps
        self.saisie = None

    def positionner(self, evenement: pygame.event.Event, nombre: int) -> int | None:
        """Convertir le clic ou le glissement en indice entre le début et la fin."""
        if evenement.type == pygame.WINDOWFOCUSLOST:
            self.glissement = False
        if evenement.type == pygame.MOUSEBUTTONDOWN and evenement.button == 1:
            zone = self.barre_progression.inflate(22, 24)
            self.glissement = zone.collidepoint(evenement.pos)
            if not self.glissement:
                return None
        elif evenement.type == pygame.MOUSEBUTTONUP and evenement.button == 1:
            if not self.glissement:
                return None
            self.glissement = False
        elif evenement.type != pygame.MOUSEMOTION or not self.glissement:
            return None
        fraction = ((evenement.pos[0] - self.barre_progression.left)
                    / self.barre_progression.width)
        return round(max(0, min(1, fraction)) * (nombre - 1))
