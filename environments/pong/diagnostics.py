"""Mesurer les rebonds et la cause de fin sans modifier le moteur."""

from .game import Pong


class Diagnostics:
    """Suivre le déplacement horizontal entre deux pas du même échange."""

    def __init__(self, game: Pong):
        """Prendre le service initial comme référence."""
        self.dx = game.ball.dx
        self.points = sum(game.scores)
        self.contacts = 0

    def observe(self, game: Pong) -> None:
        """Exclure les changements de direction dus à une remise en jeu."""
        points = sum(game.scores)
        if points == self.points and self.dx != game.ball.dx:
            self.contacts += 1
        self.points = points
        self.dx = game.ball.dx

    def result(self, game: Pong) -> dict:
        """Donner priorité à la victoire si elle tombe au dernier pas autorisé."""
        won = max(game.scores) >= game.rules.points_to_win
        return {"contacts": self.contacts, "limit_reached": not won}
