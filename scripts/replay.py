"""Comparer les images avant et après chaque commande enregistrée."""

import argparse
from pathlib import Path

import numpy as np
import pygame

from utils.display import render
from utils.recording import load
from utils.replay_panel import ReplayPanel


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
        pygame.font.init()
        view_width = (2 * width + 1) * 8
        window_width = max(850, view_width)
        window_height = height * 8 + ReplayPanel.height
        screen = pygame.display.set_mode((window_width, window_height))
        view = screen.subsurface(
            ((window_width - view_width) // 2, 0, view_width, height * 8)
        )
        panel = ReplayPanel(screen, seed, fps)
        clock = pygame.time.Clock()
        elapsed = 0.0
        index = 0
        paused = True
        divider = np.ones((1, height, 1), dtype=np.uint8)
        while True:
            keys = " + ".join(actions[index]) or "aucune touche"
            pygame.display.set_caption(
                f"Pas {index + 1}/{len(actions)} | {keys} | graine {seed}"
            )
            panel.draw(index, actions, paused)
            render(view, np.concatenate(
                (frames[index], divider, frames[index + 1]), axis=2
            ))
            delta_ms = clock.tick(max(60, panel.fps))
            if not paused:
                elapsed += delta_ms * panel.fps / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if panel.change_speed(event):
                    continue
                target = panel.seek(event, len(actions))
                if target is not None:
                    index = target
                    paused = True
                    continue
                if panel.handle(event):
                    paused = True
                    continue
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
            if paused:
                elapsed = 0.0
            elif elapsed >= 1:
                elapsed -= 1
                index = min(index + 1, len(actions) - 1)
                if index == len(actions) - 1:
                    paused = True
                    elapsed = 0.0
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
