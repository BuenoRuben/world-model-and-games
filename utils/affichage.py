"""Affichage commun au jeu et à la relecture des images binaires."""

import numpy as np
import pygame


def rendre(ecran: pygame.Surface, image: np.ndarray) -> None:
    """Afficher les pixels binaires sans interpolation ni superposition."""
    pixels = image[0] * 255
    rgb = np.repeat(pixels[:, :, None], 3, axis=2)
    hauteur, largeur = pixels.shape
    surface = pygame.image.frombuffer(rgb, (largeur, hauteur), "RGB")
    ecran.blit(pygame.transform.scale(surface, ecran.get_size()), (0, 0))
    pygame.display.flip()
