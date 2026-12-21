"""Affichage commun au jeu et à la relecture des images binaires."""

import numpy as np
import pygame


def render(screen: pygame.Surface, frame: np.ndarray) -> None:
    """Afficher les pixels binaires sans interpolation ni superposition."""
    pixels = frame[0] * 255
    rgb = np.repeat(pixels[:, :, None], 3, axis=2)
    height, width = pixels.shape
    surface = pygame.image.frombuffer(rgb, (width, height), "RGB")
    screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))
    pygame.display.flip()
