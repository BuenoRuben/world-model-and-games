"""Bandeau de la visionneuse, indépendant des pixels du jeu."""

import pygame


class BandeauRelecture:
    """Afficher la transition et permettre de parcourir ou copier les touches."""

    hauteur = 212

    def __init__(self, ecran: pygame.Surface, graine: int, fps: int):
        """Réserver la zone inférieure de la fenêtre."""
        self.ecran = ecran
        self.haut = ecran.get_height() - self.hauteur
        self.largeur = ecran.get_width()
        self.graine = graine
        self.fps = fps
        self.ralentir = pygame.Rect(self.largeur - 200, self.haut + 44, 36, 34)
        self.accelerer = pygame.Rect(self.largeur - 56, self.haut + 44, 36, 34)
        self.encadre_cadence = pygame.Rect(self.largeur - 158, self.haut + 44, 96, 34)
        self.saisie: str | None = None
        self.glissement = False
        self.barre_progression = pygame.Rect(22, self.haut + 16, self.largeur - 44, 6)
        self.police = pygame.font.SysFont("segoeui", 17)
        self.gras = pygame.font.SysFont("segoeui", 18, bold=True)
        self.encadre = pygame.Rect(20, self.haut + 89, self.largeur - 40, 43)
        self.indice = -1
        self.decalage = 0
        self.message = ""
        self.touches = ""
        self.limite = 0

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

    def _raccourcis(self) -> None:
        """Distinguer chaque touche de son action et séparer les groupes."""
        echap = "Annuler" if self.saisie is not None else "Fermer"
        groupes = [("←", "Pas précédent"), ("→", "Pas suivant"),
                   ("Espace", "Lecture / pause"), ("Échap", echap)]
        y = self.haut + 184
        for i, (touche, libelle) in enumerate(groupes):
            x = 20 + i * (self.largeur - 20) // 4
            if i:
                self.ecran.fill("#41516B", (x - 16, y - 12, 1, 24))
            largeur = 40 if i < 2 else self.gras.size(touche)[0] + 24
            encadre = pygame.Rect(x, y - 16, largeur, 32)
            pygame.draw.rect(self.ecran, "#263650", encadre, border_radius=6)
            pygame.draw.rect(self.ecran, "#7184A2", encadre, 1, border_radius=6)
            if i < 2:
                direction = -1 if i == 0 else 1
                pointe = encadre.centerx + direction * 9
                base = pointe - direction * 7
                pygame.draw.lines(self.ecran, "white", False,
                                  [(base, y - 7), (pointe, y), (base, y + 7)], 2)
                pygame.draw.line(self.ecran, "white", (pointe, y),
                                 (pointe - direction * 18, y), 2)
            else:
                texte = self.gras.render(touche, True, "white")
                self.ecran.blit(texte, texte.get_rect(center=encadre.center))
            commande = self.police.render(libelle, True, "#D1DAE9")
            self.ecran.blit(
                commande, commande.get_rect(midleft=(encadre.right + 10, y))
            )

    def traiter(self, evenement: pygame.event.Event) -> bool:
        """Suspendre la lecture quand on consulte ou copie la commande affichée."""
        if evenement.type == pygame.MOUSEWHEEL and self.limite:
            self.decalage = max(0, min(self.limite, self.decalage - evenement.y * 100))
            return True
        if (evenement.type == pygame.MOUSEBUTTONDOWN and evenement.button == 1
                and self.encadre.collidepoint(evenement.pos) and self.touches):
            try:
                if not pygame.scrap.get_init():
                    pygame.scrap.init()
                pygame.scrap.put(pygame.SCRAP_TEXT, self.touches.encode() + b"\0")
                self.message = "Touches copiées"
            except (pygame.error, NotImplementedError):
                self.message = "Copie indisponible"
            return True
        return False

    def dessiner(self, indice: int, commandes: list[list[str]], en_pause: bool) -> None:
        """Relier la commande aux deux images et afficher les raccourcis."""
        if indice != self.indice:
            self.indice = indice
            self.decalage = 0
            self.message = ""
        self.touches = " + ".join(commandes[indice])
        ecran = self.ecran
        y = self.haut
        blanc = "#F5F7FC"
        accent = "#68E5CC"
        ecran.fill("#131C2C", (0, y, self.largeur, self.hauteur))
        progression = round(
            self.barre_progression.width * indice / max(1, len(commandes) - 1)
        )
        pygame.draw.rect(ecran, "#425471", self.barre_progression, border_radius=3)
        ecran.fill(accent, (self.barre_progression.x, self.barre_progression.y,
                            progression, self.barre_progression.height))
        centre = (self.barre_progression.x + progression,
                  self.barre_progression.centery)
        pygame.draw.circle(ecran, accent, centre, 9)
        pygame.draw.circle(ecran, blanc, centre, 4)
        y += 28
        graine = self.gras.render(f"Graine   {self.graine}", True, blanc)
        ecran.blit(graine, graine.get_rect(topleft=(285, y + 6)))
        for rectangle, symbole in ((self.ralentir, "-"), (self.accelerer, "+")):
            pygame.draw.rect(ecran, "#294657", rectangle, border_radius=6)
            icone = self.gras.render(symbole, True, accent)
            ecran.blit(icone, icone.get_rect(center=rectangle.center))
        edition = self.saisie is not None
        bordure = accent if edition else "#7184A2"
        pygame.draw.rect(ecran, bordure, self.encadre_cadence, 1, border_radius=6)
        valeur = f"{self.saisie}|" if edition else str(self.fps)
        cadence = self.gras.render(f"{valeur} FPS", True, blanc)
        ecran.blit(cadence, cadence.get_rect(center=self.encadre_cadence.center))
        etat = "Pause" if en_pause else "Lecture"
        titre = f"{etat}    ·    Pas {indice + 1} / {len(commandes)}"
        ecran.blit(self.gras.render(titre, True, accent), (20, y + 6))
        info = f"À gauche, image {indice} avant la commande.  À droite, image "
        info += f"{indice + 1} après la commande."
        ecran.blit(self.police.render(info, True, blanc), (20, y + 31))
        pygame.draw.rect(ecran, "#24344C", self.encadre, border_radius=7)
        ecran.blit(self.gras.render("Touches", True, accent), (32, y + 70))
        zone = self.encadre.inflate(-24, -4)
        zone.left += 92
        zone.width -= 92
        texte = self.gras.render(self.touches or "Aucune touche", True, blanc)
        self.limite = max(0, texte.get_width() - zone.width)
        ecran.blit(texte, (zone.x, y + 70), (self.decalage, 0, zone.width, 38))
        indication = self.message or (
            "Cliquer pour tout copier" if self.touches else ""
        )
        if self.limite:
            indication += "    ·    Molette pour défiler"
        ecran.blit(self.police.render(indication, True, accent), (20, y + 105))
        if edition:
            invite = self.police.render("Entrée pour valider · Échap pour annuler",
                                        True, accent)
            ecran.blit(invite, invite.get_rect(topright=(self.largeur - 20, y + 105)))
        self._raccourcis()
