"""Jouer au clavier à un environnement, avec ou sans enregistrement."""

import pygame

from environments.base import EnvironnementBase
from utils.affichage import rendre
from utils.clavier import Clavier
from utils.enregistrement import Enregistreur


def jouer_partie(jeu: EnvironnementBase, titre: str, config: dict, *,
                 fps: int, echelle: int, enregistrer: bool = False) -> None:
    """Lancer une partie et garder sa dernière image jusqu'à la fermeture."""
    pygame.display.init()
    try:
        ecran = pygame.display.set_mode((jeu.largeur * echelle, jeu.hauteur * echelle))
        pygame.display.set_caption(titre)
        horloge = pygame.time.Clock()
        clavier = Clavier()
        initiale = jeu.rendre().numpy()
        enregistreur = Enregistreur(config, initiale) if enregistrer else None
        rendre(ecran, initiale)
        termine = False
        while True:
            horloge.tick(fps)
            evenements = pygame.event.get()
            if any(evenement.type == pygame.QUIT for evenement in evenements):
                return
            touches = clavier.lire(evenements)
            if not termine:
                image, termine = jeu.avancer(touches)
                pixels = image.numpy()
                rendre(ecran, pixels)
                if enregistreur is not None:
                    enregistreur.ajouter(touches, pixels)
                    if termine:
                        chemin = enregistreur.sauvegarder()
                        print(f"Match enregistré dans {chemin}")
    finally:
        pygame.display.quit()
