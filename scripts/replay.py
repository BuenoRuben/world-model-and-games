"""Comparer les images avant et après chaque commande enregistrée."""

import argparse
from pathlib import Path

import numpy as np
import pygame

from utils.display import render
from utils.recording import load


def replay(path: Path, fps: int = 10) -> None:
    """Parcourir les transitions archivées ou recalculées."""
    match = load(path)
    frames = match.render()
    actions, seed = match.actions, match.seed
    _, channels, height, width = frames.shape
    if channels != 1 or frames.max() > 1:
        raise ValueError("La visionneuse attend des images binaires à un canal")
    if fps < 1:
        raise ValueError("La cadence doit être positive")
    pygame.display.init()
    try:
        view = pygame.display.set_mode(((2 * width + 1) * 8, height * 8))
        clock = pygame.time.Clock()
        index = 0
        paused = True
        divider = np.ones((1, height, 1), dtype=np.uint8)
        while True:
            keys = " + ".join(actions[index]) or "aucune touche"
            pygame.display.set_caption(
                f"Pas {index + 1}/{len(actions)} | {keys} | graine {seed}"
            )
            render(view, np.concatenate(
                (frames[index], divider, frames[index + 1]), axis=2
            ))
            clock.tick(fps)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_SPACE:
                    paused = not paused
                if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    paused = True
                    delta = 1 if event.key == pygame.K_RIGHT else -1
                    index = max(0, min(index + delta, len(actions) - 1))
            if not paused and index < len(actions) - 1:
                index += 1
            else:
                paused = True
    finally:
        pygame.display.quit()


def main() -> None:
    """Lire le fichier choisi à la cadence demandée."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    replay(args.path, args.fps)


if __name__ == "__main__":
    main()
