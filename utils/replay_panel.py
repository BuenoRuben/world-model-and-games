"""Bandeau de la visionneuse, indépendant des pixels du jeu."""

import pygame


class ReplayPanel:
    """Afficher la transition et permettre de parcourir ou copier les touches."""

    height = 212

    def __init__(self, screen: pygame.Surface):
        """Réserver la zone inférieure de la fenêtre."""
        self.screen = screen
        self.top = screen.get_height() - self.height
        self.width = screen.get_width()
        self.track = pygame.Rect(22, self.top + 16, self.width - 44, 6)
        self.font = pygame.font.SysFont("segoeui", 17)
        self.bold = pygame.font.SysFont("segoeui", 18, bold=True)
        self.box = pygame.Rect(20, self.top + 89, self.width - 40, 43)

    def draw(self, index: int, actions: list[list[str]], paused: bool) -> None:
        """Relier la commande aux deux images et afficher les raccourcis."""
        self.keys = " + ".join(actions[index])
        screen = self.screen
        y = self.top
        white = "#F5F7FC"
        accent = "#68E5CC"
        screen.fill("#131C2C", (0, y, self.width, self.height))
        progress = round(self.track.width * index / max(1, len(actions) - 1))
        pygame.draw.rect(screen, "#425471", self.track, border_radius=3)
        screen.fill(accent, (self.track.x, self.track.y, progress, self.track.height))
        y += 28
        state = "Pause" if paused else "Lecture"
        title = f"{state}    ·    Pas {index + 1} / {len(actions)}"
        screen.blit(self.bold.render(title, True, accent), (20, y + 6))
        info = f"À gauche, image {index} avant la commande.  À droite, image "
        info += f"{index + 1} après la commande."
        screen.blit(self.font.render(info, True, white), (20, y + 31))
        pygame.draw.rect(screen, "#24344C", self.box, border_radius=7)
        screen.blit(self.bold.render("Touches", True, accent), (32, y + 70))
        area = self.box.inflate(-24, -4)
        area.left += 92
        area.width -= 92
        text = self.bold.render(self.keys or "Aucune touche", True, white)
        screen.blit(text, (area.x, y + 70), area.move(-area.x, -area.y))
        help_text = "Gauche / Droite    Pas précédent / suivant       "
        help_text += "Espace    Lecture / pause       Échap    Fermer"
        screen.blit(self.font.render(help_text, True, white), (20, y + 145))
