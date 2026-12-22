"""Dessiner une observation binaire sans ouvrir de fenêtre."""

import torch

from .regles import Regles


def rendre_image(
    regles: Regles,
    raquettes: list[int],
    balle: tuple[int, int],
    scores: list[int],
) -> torch.Tensor:
    """Dessiner le score, les raquettes et la balle sur une nouvelle image."""
    image = torch.zeros((1, regles.hauteur, regles.largeur), dtype=torch.uint8)
    for joueur, x in enumerate(regles.x_raquettes):
        y = raquettes[joueur]
        image[0, y:y + regles.hauteur_raquette, x:x + regles.largeur_raquette] = 1
        for point in range(scores[joueur]):
            decalage = 2 * point + 1
            colonne = decalage if joueur == 0 else regles.largeur - 1 - decalage
            image[0, 1:regles.hauteur_score - 1, colonne] = 1

    x, y = balle
    image[0, y:y + regles.taille_balle, x:x + regles.taille_balle] = 1
    return image
