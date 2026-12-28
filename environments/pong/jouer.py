"""Jouer à deux à partir des mêmes images que le modèle."""

import pygame

from utils.affichage import rendre
from utils.clavier import Clavier
from utils.enregistrement import Enregistreur
from .jeu import Pong


def jouer(config: dict, *, enregistrer: bool = False) -> None:
    """Lancer un match et conserver le score final jusqu'à la fermeture."""
    jeu = Pong(config)
    echelle = jeu.regles.echelle
    pygame.display.init()
    try:
        ecran = pygame.display.set_mode((jeu.largeur * echelle, jeu.hauteur * echelle))
        pygame.display.set_caption("Traverse")
        horloge = pygame.time.Clock()
        clavier = Clavier()
        initiale = jeu.rendre().numpy()
        enregistreur = Enregistreur(config, initiale) if enregistrer else None
        rendre(ecran, initiale)
        while True:
            horloge.tick(jeu.regles.fps)
            evenements = pygame.event.get()
            if any(evenement.type == pygame.QUIT for evenement in evenements):
                return
            touches = clavier.lire(evenements)
            if not jeu.termine:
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
