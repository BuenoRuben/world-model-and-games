"""Match de raquettes sans dépendance à la fenêtre."""

from random import Random

from torch import Tensor

from environments.base import BaseEnvironment

from .controls import encode_keys, move_paddles
from .physics import Ball
from .render import render_frame
from .rules import Rules


class Pong(BaseEnvironment):
    """Un épisode s'étend du premier service à la victoire ou à la limite de pas."""

    channels = 1
    pixel_min = 0
    pixel_max = 1
    recommended_history_length = 2

    def __init__(self, config: dict):
        """Charger les paramètres du jeu et la longueur choisie par le modèle."""
        super().__init__(config["dynamics"]["history_length"])
        self.rules = Rules(**config["games"]["pong"])
        self.width = self.rules.width
        self.height = self.rules.height
        self.reset(config["experiment"]["seed"])

    def _serve(self, receiver: int) -> None:
        """Placer la balle au centre du terrain en direction du receveur."""
        size = self.rules.ball_size
        self.ball = Ball(
            x=(self.width - size) // 2,
            y=(self.height + self.rules.score_height - size) // 2,
            dx=-1 if receiver == 0 else 1,
            dy=-1,
        )

    def reset(self, seed: int = 42) -> Tensor:
        """Réinitialiser le match et tirer le côté du premier service."""
        self.scores = [0, 0]
        self.done = False
        self.steps = 0
        center = (self.height + self.rules.score_height) // 2
        self.paddles = [center - self.rules.paddle_height // 2] * 2
        self._serve(Random(seed).randrange(2))
        return self._initial_history()

    def step(self, keys: list[str]) -> tuple[Tensor, bool]:
        """Jouer une image, avec remise en jeu immédiate après un point non final."""
        if self.done:
            raise RuntimeError("Match terminé, appeler reset() pour rejouer")
        move_paddles(
            self.paddles, keys, self.rules.score_height,
            self.height - self.rules.paddle_height,
        )
        scorer = self.ball.advance(self.rules, self.paddles)
        self.steps += 1
        self.done = self.steps >= self.rules.max_episode_steps
        if scorer is not None:
            self.scores[scorer] += 1
            self.done = self.done or self.scores[scorer] >= self.rules.points_to_win
            if not self.done:
                self._serve(scorer)
        return self.render(), self.done

    def render(self) -> Tensor:
        """Produire l'image complète, score inclus."""
        return render_frame(
            self.rules, self.paddles, (self.ball.x, self.ball.y), self.scores
        )

    def encode_inputs(self, keys: list[str]) -> Tensor:
        """Encoder Z, S, haut, bas dans cet ordre."""
        return encode_keys(keys)


def create_game(settings: dict, seed: int) -> Pong:
    """Rejouer les règles archivées sans dépendre de la configuration courante."""
    return Pong({
        "games": {"pong": settings},
        "experiment": {"seed": seed},
        "dynamics": {"history_length": 1},
    })
