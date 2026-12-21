"""Jouer à deux à partir des mêmes images que le modèle."""

from pathlib import Path

import numpy as np
import pygame

from utils.display import render
from utils.recording import Recording
from .game import Pong


def play(config: dict, *, record: bool = False) -> None:
    """Lancer un match et conserver le score final jusqu'à la fermeture."""
    game = Pong(config)
    scale = game.rules.scale
    pygame.display.init()
    try:
        screen = pygame.display.set_mode((game.width * scale, game.height * scale))
        pygame.display.set_caption("Traverse")
        clock = pygame.time.Clock()
        held = set()
        initial = game.render().numpy()
        frames = [initial]
        actions = []
        render(screen, initial)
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
                keys = sorted(pygame.key.name(key) for key in held | pressed)
                frame, done = game.step(keys)
                pixels = frame.numpy()
                render(screen, pixels)
                if record:
                    actions.append(keys)
                    frames.append(pixels)
                    if done:
                        experiment = config["experiment"]
                        name = experiment["game"]
                        match = Recording(
                            name, config["games"][name], experiment["seed"],
                            actions, np.stack(frames),
                        )
                        path = match.save(Path(experiment["data_dir"]) / name)
                        print(f"Match enregistré dans {path}")
    finally:
        pygame.display.quit()
