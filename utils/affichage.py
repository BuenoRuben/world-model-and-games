"""Affichage sans interpolation des pixels du jeu et des reconstructions."""

import numpy as np
import pygame


def surface_image(image: np.ndarray) -> pygame.Surface:
    """Convertir une image normalisée (C, H, W) en surface RGB sans la modifier."""
    if image.ndim != 3 or image.shape[0] not in (1, 3):
        raise ValueError("Une image doit avoir un ou trois canaux")
    pixels = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    if pixels.shape[0] == 1:
        pixels = np.repeat(pixels, 3, axis=0)
    return pygame.surfarray.make_surface(pixels.transpose(2, 1, 0))


def rendre(ecran: pygame.Surface, image: np.ndarray) -> None:
    """Afficher les pixels binaires sans interpolation ni superposition."""
    ecran.blit(pygame.transform.scale(surface_image(image), ecran.get_size()), (0, 0))
    pygame.display.flip()
