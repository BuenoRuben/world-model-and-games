"""Mouvement de la balle sur une grille de pixels."""

from dataclasses import dataclass

from .rules import Rules


@dataclass
class Ball:
    """Coordonnées du coin supérieur gauche et déplacements par image."""

    x: int
    y: int
    dx: int
    dy: int

    def advance(self, rules: Rules, paddles: list[int]) -> int | None:
        """Avancer et renvoyer le joueur qui marque, le cas échéant."""
        y_next = self.y + self.dy
        if not rules.score_height <= y_next <= rules.height - rules.ball_size:
            self.dy *= -1
        self.y += self.dy

        left, right = rules.paddle_x
        side = 0 if self.dx < 0 else 1
        contact = left + rules.paddle_width if side == 0 else right - rules.ball_size
        if self.x == contact:
            top = paddles[side]
            if self.y + rules.ball_size <= top or self.y >= top + rules.paddle_height:
                # La balle a dépassé la face de la raquette.
                self.x += self.dx
                return 1 - side
            self.dx *= -1
            # Les extrémités orientent le retour. Le centre conserve la pente.
            impact = 2 * (self.y - top) + rules.ball_size - rules.paddle_height
            if abs(impact) * 3 > rules.paddle_height:
                self.dy = 1 if impact > 0 else -1

        self.x += self.dx
        return None
