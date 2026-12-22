"""Comparer les images avant et après chaque commande enregistrée."""

import argparse
from pathlib import Path

import numpy as np
import pygame

from utils.affichage import rendre
from utils.enregistrement import charger
from utils.bandeau_relecture import BandeauRelecture


def relire(chemin: Path, fps: int = 10) -> None:
    """Parcourir les transitions archivées ou recalculées."""
    match = charger(chemin)
    images = match.rendre()
    commandes, graine = match.commandes, match.graine
    _, canaux, hauteur, largeur = images.shape
    if canaux != 1 or images.max() > 1:
        raise ValueError("La visionneuse attend des images binaires à un canal")
    if fps < 1:
        raise ValueError("La cadence doit être positive")
    pygame.display.init()
    try:
        pygame.font.init()
        largeur_vue = (2 * largeur + 1) * 8
        largeur_fenetre = max(850, largeur_vue)
        hauteur_fenetre = hauteur * 8 + BandeauRelecture.hauteur
        ecran = pygame.display.set_mode((largeur_fenetre, hauteur_fenetre))
        vue = ecran.subsurface(
            ((largeur_fenetre - largeur_vue) // 2, 0, largeur_vue, hauteur * 8)
        )
        bandeau = BandeauRelecture(ecran, graine, fps)
        horloge = pygame.time.Clock()
        temps_ecoule = 0.0
        indice = 0
        en_pause = True
        separateur = np.ones((1, hauteur, 1), dtype=np.uint8)
        while True:
            touches = " + ".join(commandes[indice]) or "aucune touche"
            pygame.display.set_caption(
                f"Pas {indice + 1}/{len(commandes)} | {touches} | graine {graine}"
            )
            bandeau.dessiner(indice, commandes, en_pause)
            rendre(vue, np.concatenate(
                (images[indice], separateur, images[indice + 1]), axis=2
            ))
            delta_ms = horloge.tick(max(60, bandeau.fps))
            if not en_pause:
                temps_ecoule += delta_ms * bandeau.fps / 1000
            for evenement in pygame.event.get():
                if evenement.type == pygame.QUIT:
                    return
                if bandeau.changer_cadence(evenement):
                    continue
                cible = bandeau.positionner(evenement, len(commandes))
                if cible is not None:
                    indice = cible
                    en_pause = True
                    continue
                if bandeau.traiter(evenement):
                    en_pause = True
                    continue
                if evenement.type != pygame.KEYDOWN:
                    continue
                if evenement.key == pygame.K_ESCAPE:
                    return
                if evenement.key == pygame.K_SPACE:
                    en_pause = not en_pause
                if evenement.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    en_pause = True
                    delta = 1 if evenement.key == pygame.K_RIGHT else -1
                    indice = max(0, min(indice + delta, len(commandes) - 1))
            if en_pause:
                temps_ecoule = 0.0
            elif temps_ecoule >= 1:
                temps_ecoule -= 1
                indice = min(indice + 1, len(commandes) - 1)
                if indice == len(commandes) - 1:
                    en_pause = True
                    temps_ecoule = 0.0
    finally:
        pygame.display.quit()


def main() -> None:
    """Lire le fichier choisi à la cadence demandée."""
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("chemin", type=Path)
    analyseur.add_argument("--fps", type=int, default=10)
    arguments = analyseur.parse_args()
    relire(arguments.chemin, arguments.fps)


if __name__ == "__main__":
    main()
