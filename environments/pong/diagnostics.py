"""Mesurer les rebonds et la cause de fin sans modifier le moteur."""

from .jeu import Pong


class Diagnostics:
    """Suivre le déplacement horizontal entre deux pas du même échange."""

    def __init__(self, jeu: Pong):
        """Prendre le service initial comme référence."""
        self.dx = jeu.balle.dx
        self.points = sum(jeu.scores)
        self.contacts = 0

    def observer(self, jeu: Pong) -> None:
        """Exclure les changements de direction dus à une remise en jeu."""
        points = sum(jeu.scores)
        if points == self.points and self.dx != jeu.balle.dx:
            self.contacts += 1
        self.points = points
        self.dx = jeu.balle.dx

    def resultat(self, jeu: Pong) -> dict:
        """Donner priorité à la victoire si elle tombe au dernier pas autorisé."""
        gagne = max(jeu.scores) >= jeu.regles.points_victoire
        return {"contacts": self.contacts, "limite_atteinte": not gagne}
