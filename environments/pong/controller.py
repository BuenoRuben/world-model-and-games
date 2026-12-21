"""Piloter les deux raquettes avec une commande aléatoire orientée vers la balle."""

from dataclasses import dataclass
from random import Random

import pygame

from .controls import KEY_ORDER
from .game import Pong


def _extra_keys() -> tuple[str, ...]:
    """Recenser les touches nommées comme au clavier, en éliminant les alias."""
    names = {pygame.key.name(code) for name, code in vars(pygame).items()
             if name.startswith("K_")}
    return tuple(sorted(names.difference(KEY_ORDER, {""})))


EXTRA_KEYS = _extra_keys()


@dataclass(frozen=True)
class Parameters:
    """Réglages propres à Pong, appliqués à chaque nouvelle commande."""

    min_hold_steps: int = 2
    max_hold_steps: int = 10
    toward_probability: float = 0.5
    away_if_not_toward: float = 0.5
    both_if_stationary: float = 0.5
    extra_key_probability: float = 0.005
    extra_keys: tuple[str, ...] = EXTRA_KEYS

    def __post_init__(self):
        """Refuser les intervalles vides et les probabilités hors de [0, 1]."""
        if (type(self.min_hold_steps) is not int or type(self.max_hold_steps) is not int
                or not 1 <= self.min_hold_steps <= self.max_hold_steps):
            raise ValueError("Durées de maintien entières attendues avec 1 ≤ min ≤ max")
        for value in (self.toward_probability, self.away_if_not_toward,
                      self.both_if_stationary, self.extra_key_probability):
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError("Probabilité attendue entre 0 et 1")


class Controller:
    """Tirer une seule commande pour les deux raquettes et les touches sans effet."""

    def __init__(self, seed: int, parameters: Parameters):
        """Démarrer un épisode avec son générateur et sans action en attente."""
        self.random = Random(seed)
        self.parameters = parameters
        self.remaining = 0
        self.keys = []

    def _directions(self, offset: int, up: str, down: str) -> list[str]:
        """Choisir la direction de référence au hasard si les centres coïncident."""
        p = self.parameters
        below = offset > 0 if offset else self.random.choice((True, False))
        toward, away = (down, up) if below else (up, down)
        if self.random.random() < p.toward_probability:
            return [toward]
        if self.random.random() < p.away_if_not_toward:
            return [away]
        return [up, down] if self.random.random() < p.both_if_stationary else []

    def choose_action(self, game: Pong) -> list[str]:
        """Maintenir la commande complète, même si la balle change de direction."""
        if self.remaining == 0:
            p = self.parameters
            self.remaining = self.random.randint(p.min_hold_steps, p.max_hold_steps)
            # Doubler les centres conserve les demi-pixels des dimensions impaires.
            ball_center = 2 * game.ball.y + game.rules.ball_size
            keys = []
            for side, top in enumerate(game.paddles):
                offset = ball_center - (2 * top + game.rules.paddle_height)
                keys.extend(self._directions(offset, *KEY_ORDER[2 * side:2 * side + 2]))
            keys.extend(key for key in p.extra_keys
                        if self.random.random() < p.extra_key_probability)
            self.keys = sorted(keys)
        self.remaining -= 1
        return self.keys.copy()
