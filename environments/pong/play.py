"""Jouer à deux à partir des mêmes images que le modèle."""

import numpy as np
import pygame
from torch import Tensor

from .game import Pong


def _draw(screen: pygame.Surface, frame: Tensor) -> None:
    """Afficher les pixels binaires sans interpolation ni superposition."""
    pixels = frame[0].numpy() * 255
    rgb = np.repeat(pixels[:, :, None], 3, axis=2)
    height, width = pixels.shape
    surface = pygame.image.frombuffer(rgb, (width, height), "RGB")
    screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))
    pygame.display.flip()


def play(config: dict) -> None:
    """Lancer un match et conserver le score final jusqu'à la fermeture."""
    game = Pong(config)
    scale = game.rules.scale
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((game.width * scale, game.height * scale))
        pygame.display.set_caption("Traverse")
        clock = pygame.time.Clock()
        held = set()
        _draw(screen, game.render())
        while True:
            clock.tick(game.rules.fps)
            # Une pression brève entre deux images doit durer au moins un pas.
            pressed = set()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.WINDOWFOCUSLOST:
                    held.clear()
                    pressed.clear()
                elif event.type == pygame.KEYDOWN:
                    held.add(event.key)
                    pressed.add(event.key)
                elif event.type == pygame.KEYUP:
                    held.discard(event.key)
            if not game.done:
                keys = [pygame.key.name(key) for key in held | pressed]
                frame, _ = game.step(keys)
                _draw(screen, frame)
    finally:
        pygame.display.quit()
