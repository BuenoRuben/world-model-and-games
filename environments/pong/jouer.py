"""Jouer à deux à partir des mêmes images que le modèle."""

import pygame

from utils.affichage import rendre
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
        maintenues = set()
        initiale = jeu.rendre().numpy()
        enregistreur = Enregistreur(config, initiale) if enregistrer else None
        rendre(ecran, initiale)
        while True:
            horloge.tick(jeu.regles.fps)
            # Une pression brève entre deux images doit durer au moins un pas.
            presses = set()
            for evenement in pygame.event.get():
                if evenement.type == pygame.QUIT:
                    return
                if evenement.type == pygame.WINDOWFOCUSLOST:
                    maintenues.clear()
                    presses.clear()
                elif evenement.type == pygame.KEYDOWN:
                    maintenues.add(evenement.key)
                    presses.add(evenement.key)
                elif evenement.type == pygame.KEYUP:
                    maintenues.discard(evenement.key)
            if not jeu.termine:
                touches = sorted(
                    pygame.key.name(touche) for touche in maintenues | presses
                )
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
