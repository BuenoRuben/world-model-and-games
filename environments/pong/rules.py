"""Dimensions et réglages du match."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Rules:
    """Paramètres de games.pong, exprimés en pixels de l'image du modèle."""

    width: int
    height: int
    fps: int
    scale: int
    points_to_win: int
    max_episode_steps: int
    score_height: int
    ball_size: int
    paddle_width: int
    paddle_height: int
    paddle_margin: int

    def __post_init__(self):
        """Vérifier que le terrain et les scores tiennent dans l'image."""
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field.name} doit être un entier positif")
        if self.score_height < 3 or 4 * self.points_to_win > self.width:
            raise ValueError("Espace insuffisant pour les barres du score")
        if self.height - self.score_height <= self.paddle_height + self.ball_size:
            raise ValueError("Terrain trop bas pour les raquettes et la balle")
        side_space = self.paddle_margin + self.paddle_width + 1
        if self.width < 2 * side_space + self.ball_size:
            raise ValueError("Terrain trop étroit pour le service")

    @property
    def paddle_x(self) -> tuple[int, int]:
        """Renvoyer le bord gauche de chaque raquette."""
        return self.paddle_margin, self.width - self.paddle_margin - self.paddle_width
