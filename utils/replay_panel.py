"""Bandeau de la visionneuse, indépendant des pixels du jeu."""

import pygame


class ReplayPanel:
    """Afficher la transition et permettre de parcourir ou copier les touches."""

    height = 212

    def __init__(self, screen: pygame.Surface, seed: int, fps: int):
        """Réserver la zone inférieure de la fenêtre."""
        self.screen = screen
        self.top = screen.get_height() - self.height
        self.width = screen.get_width()
        self.seed = seed
        self.fps = fps
        self.slower = pygame.Rect(self.width - 200, self.top + 44, 36, 34)
        self.faster = pygame.Rect(self.width - 56, self.top + 44, 36, 34)
        self.speed_box = pygame.Rect(self.width - 158, self.top + 44, 96, 34)
        self.draft: str | None = None
        self.dragging = False
        self.track = pygame.Rect(22, self.top + 16, self.width - 44, 6)
        self.font = pygame.font.SysFont("segoeui", 17)
        self.bold = pygame.font.SysFont("segoeui", 18, bold=True)
        self.box = pygame.Rect(20, self.top + 89, self.width - 40, 43)
        self.index = -1
        self.offset = 0
        self.message = ""
        self.keys = ""
        self.limit = 0

    def change_speed(self, event: pygame.event.Event) -> bool:
        """Modifier la cadence sans interrompre la lecture ni changer de pas."""
        if event.type == pygame.WINDOWFOCUSLOST:
            self.draft = None
        if self.draft is not None:
            if event.type == pygame.TEXTINPUT:
                for digit in event.text:
                    if digit in "0123456789" and len(self.draft) < 4:
                        self.draft += digit
                return True
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self._commit_speed()
                elif event.key == pygame.K_ESCAPE:
                    self.draft = None
                elif event.key == pygame.K_BACKSPACE:
                    self.draft = self.draft[:-1]
                return True
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return False
        if self.speed_box.collidepoint(event.pos):
            self.draft = ""
            return True
        self._commit_speed()
        if self.slower.collidepoint(event.pos):
            self.fps = max(1, self.fps - 1)
        elif self.faster.collidepoint(event.pos):
            self.fps += 1
        else:
            return False
        return True

    def _commit_speed(self) -> None:
        """Conserver la cadence précédente si la saisie est vide ou nulle."""
        if self.draft:
            self.fps = int(self.draft) or self.fps
        self.draft = None

    def seek(self, event: pygame.event.Event, count: int) -> int | None:
        """Convertir le clic ou le glissement en indice entre le début et la fin."""
        if event.type == pygame.WINDOWFOCUSLOST:
            self.dragging = False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.dragging = self.track.inflate(22, 24).collidepoint(event.pos)
            if not self.dragging:
                return None
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if not self.dragging:
                return None
            self.dragging = False
        elif event.type != pygame.MOUSEMOTION or not self.dragging:
            return None
        fraction = (event.pos[0] - self.track.left) / self.track.width
        return round(max(0, min(1, fraction)) * (count - 1))

    def _shortcuts(self) -> None:
        """Distinguer chaque touche de son action et séparer les groupes."""
        escape = "Annuler" if self.draft is not None else "Fermer"
        groups = [("←", "Pas précédent"), ("→", "Pas suivant"),
                  ("Espace", "Lecture / pause"), ("Échap", escape)]
        y = self.top + 184
        for i, (key, label) in enumerate(groups):
            x = 20 + i * (self.width - 20) // 4
            if i:
                self.screen.fill("#41516B", (x - 16, y - 12, 1, 24))
            width = 40 if i < 2 else self.bold.size(key)[0] + 24
            box = pygame.Rect(x, y - 16, width, 32)
            pygame.draw.rect(self.screen, "#263650", box, border_radius=6)
            pygame.draw.rect(self.screen, "#7184A2", box, 1, border_radius=6)
            if i < 2:
                direction = -1 if i == 0 else 1
                tip = box.centerx + direction * 9
                base = tip - direction * 7
                pygame.draw.lines(self.screen, "white", False,
                                  [(base, y - 7), (tip, y), (base, y + 7)], 2)
                pygame.draw.line(self.screen, "white", (tip, y),
                                 (tip - direction * 18, y), 2)
            else:
                text = self.bold.render(key, True, "white")
                self.screen.blit(text, text.get_rect(center=box.center))
            action = self.font.render(label, True, "#D1DAE9")
            self.screen.blit(action, action.get_rect(midleft=(box.right + 10, y)))

    def handle(self, event: pygame.event.Event) -> bool:
        """Suspendre la lecture quand on consulte ou copie la commande affichée."""
        if event.type == pygame.MOUSEWHEEL and self.limit:
            self.offset = max(0, min(self.limit, self.offset - event.y * 100))
            return True
        if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.box.collidepoint(event.pos) and self.keys):
            try:
                if not pygame.scrap.get_init():
                    pygame.scrap.init()
                pygame.scrap.put(pygame.SCRAP_TEXT, self.keys.encode() + b"\0")
                self.message = "Touches copiées"
            except (pygame.error, NotImplementedError):
                self.message = "Copie indisponible"
            return True
        return False

    def draw(self, index: int, actions: list[list[str]], paused: bool) -> None:
        """Relier la commande aux deux images et afficher les raccourcis."""
        if index != self.index:
            self.index = index
            self.offset = 0
            self.message = ""
        self.keys = " + ".join(actions[index])
        screen = self.screen
        y = self.top
        white = "#F5F7FC"
        accent = "#68E5CC"
        screen.fill("#131C2C", (0, y, self.width, self.height))
        progress = round(self.track.width * index / max(1, len(actions) - 1))
        pygame.draw.rect(screen, "#425471", self.track, border_radius=3)
        screen.fill(accent, (self.track.x, self.track.y, progress, self.track.height))
        center = (self.track.x + progress, self.track.centery)
        pygame.draw.circle(screen, accent, center, 9)
        pygame.draw.circle(screen, white, center, 4)
        y += 28
        seed = self.bold.render(f"Graine   {self.seed}", True, white)
        screen.blit(seed, seed.get_rect(topleft=(285, y + 6)))
        for rect, symbol in ((self.slower, "-"), (self.faster, "+")):
            pygame.draw.rect(screen, "#294657", rect, border_radius=6)
            icon = self.bold.render(symbol, True, accent)
            screen.blit(icon, icon.get_rect(center=rect.center))
        editing = self.draft is not None
        border = accent if editing else "#7184A2"
        pygame.draw.rect(screen, border, self.speed_box, 1, border_radius=6)
        value = f"{self.draft}|" if editing else str(self.fps)
        speed = self.bold.render(f"{value} FPS", True, white)
        screen.blit(speed, speed.get_rect(center=self.speed_box.center))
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
        self.limit = max(0, text.get_width() - area.width)
        screen.blit(text, (area.x, y + 70), (self.offset, 0, area.width, 38))
        hint = self.message or ("Cliquer pour tout copier" if self.keys else "")
        if self.limit:
            hint += "    ·    Molette pour défiler"
        screen.blit(self.font.render(hint, True, accent), (20, y + 105))
        if editing:
            prompt = self.font.render("Entrée pour valider · Échap pour annuler",
                                      True, accent)
            screen.blit(prompt, prompt.get_rect(topright=(self.width - 20, y + 105)))
        self._shortcuts()
