"""Mouvement de la balle sur une grille de pixels."""

from dataclasses import dataclass

from .regles import Regles


@dataclass
class Balle:
    """Coordonnées du coin supérieur gauche et déplacements par image."""

    x: int
    y: int
    dx: int
    dy: int

    def avancer(self, regles: Regles, raquettes: list[int]) -> int | None:
        """Avancer et renvoyer le joueur qui marque, le cas échéant."""
        y_suivant = self.y + self.dy
        if not (regles.hauteur_score <= y_suivant
                <= regles.hauteur - regles.taille_balle):
            self.dy *= -1
        self.y += self.dy

        gauche, droite = regles.x_raquettes
        cote = 0 if self.dx < 0 else 1
        contact = (gauche + regles.largeur_raquette if cote == 0
                   else droite - regles.taille_balle)
        if self.x == contact:
            haut = raquettes[cote]
            if (self.y + regles.taille_balle <= haut
                    or self.y >= haut + regles.hauteur_raquette):
                # La balle a dépassé la face de la raquette.
                self.x += self.dx
                return 1 - cote
            self.dx *= -1
            # Les extrémités orientent le retour. Le centre conserve la pente.
            impact = 2 * (self.y - haut) + regles.taille_balle - regles.hauteur_raquette
            if abs(impact) * 3 > regles.hauteur_raquette:
                self.dy = 1 if impact > 0 else -1

        self.x += self.dx
        return None
