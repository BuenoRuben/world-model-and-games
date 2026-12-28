"""Jouer dans les images prédites, sans accès au jeu d'origine."""

import pygame
from torch import Tensor

from utils.affichage import rendre
from utils.clavier import Clavier
from utils.simulation import Simulation

BANDEAU = 56


def _quitte(evenement: pygame.event.Event, bouton: pygame.Rect) -> bool:
    """Reconnaître la croix, Échap ou un clic gauche sur le bouton."""
    if evenement.type == pygame.KEYDOWN:
        return evenement.key == pygame.K_ESCAPE
    if evenement.type == pygame.MOUSEBUTTONDOWN:
        return evenement.button == 1 and bouton.collidepoint(evenement.pos)
    return evenement.type == pygame.QUIT


def jouer_simulation(simulation: Simulation, depart: Tensor, *,
                     fps: int = 10, echelle: int = 10) -> None:
    """Prédire une image par pas jusqu'à la fermeture de la fenêtre.

    La simulation continue après la fin du match, que le modèle ne prédit pas.
    """
    _, hauteur, largeur = depart.shape
    image = simulation.reinitialiser(depart)[-1]
    etendue = simulation.pixel_max - simulation.pixel_min
    pygame.display.init()
    pygame.font.init()
    try:
        cadre = pygame.Rect(0, 0, largeur * echelle, hauteur * echelle)
        ecran = pygame.display.set_mode((cadre.width, cadre.height + BANDEAU))
        pygame.display.set_caption("Simulation")
        bouton = pygame.Rect(0, 0, 120, 36)
        bouton.center = (cadre.centerx, cadre.bottom + BANDEAU // 2)
        ecran.fill("#182338")
        pygame.draw.rect(ecran, "#263650", bouton, border_radius=6)
        pygame.draw.rect(ecran, "#7184A2", bouton, 1, border_radius=6)
        texte = pygame.font.SysFont("segoeui", 18).render("Quitter", True, "white")
        ecran.blit(texte, texte.get_rect(center=bouton.center))

        zone = ecran.subsurface(cadre)
        horloge = pygame.time.Clock()
        clavier = Clavier()
        signalees = set()
        while True:
            rendre(zone, (image.numpy() - float(simulation.pixel_min)) / etendue)
            horloge.tick(fps)
            evenements = pygame.event.get()
            if any(_quitte(evenement, bouton) for evenement in evenements):
                return
            touches = clavier.lire(evenements)
            inconnues = set(touches) - set(simulation.vocabulaire)
            for touche in sorted(inconnues - signalees):
                print("Touche ignorée, inconnue du modèle : "
                      f"{touche or 'sans nom'}", flush=True)
            signalees |= inconnues
            image = simulation.step([t for t in touches if t not in inconnues])
    finally:
        pygame.font.quit()
        pygame.display.quit()
