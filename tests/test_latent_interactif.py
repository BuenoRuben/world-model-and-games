"""Vérifier le déplacement du point du latent et les boutons, sans fenêtre."""

import pygame
import pytest
import torch

from tests.test_deroulement import avance, creer_modele, pixel
from utils.latent_2d import CARTE, Carte, Controles
from utils.simulation import Simulation

POINT = (300, 200)


def test_repartir_du_latent_choisi():
    """1. Avancer depuis le point placé, sans repasser par l'ancien."""
    simulation = avance(pas_latents=-1)
    simulation.reinitialiser(pixel(0))
    simulation.step([])
    assert simulation.placer(torch.tensor([0.52])).item() == 5
    # 5,2 + 0,4 = 5,6, arrondi à 6. Réencoder l'image 5 aurait donné 5,4, donc 5.
    assert simulation.step([]).item() == 6


@pytest.mark.parametrize("encodage, choisi, images, latents", [
    ("conjoint", [0.2, 0.7], [2, 7], [0.2, 0.7]), ("separe", [0.4], [4, 4], [0.4, 0.4]),
])
def test_historique_du_latent_choisi(encodage, choisi, images, latents):
    """2. Reprendre toute la fenêtre en conjoint, répéter le latent en séparé."""
    dimension = len(choisi)
    entrees = 3  # Deux latents ou deux images, puis une touche.
    modele = creer_modele([[0.] * entrees] * dimension, [0.] * dimension, encodage, 2)
    simulation = Simulation(modele, ["x"], 0, 10, pas_latents=-1)
    simulation.reinitialiser(pixel(9))
    simulation.placer(torch.tensor(choisi))
    assert simulation.historique.flatten().tolist() == images
    assert simulation.latent.flatten().tolist() == pytest.approx(latents)


def test_aller_retour_sur_la_carte():
    """3. Retrouver le pixel de départ et rester au bord en dehors."""
    carte = Carte.__new__(Carte)
    carte.bas, carte.etendue = torch.tensor([-3., 10.]), torch.tensor([6., 2.])
    for place in ((100, 400), (250, 31), (470, 260)):
        # La conversion en entiers peut perdre un pixel.
        assert carte.position(carte.latent(place)) == pytest.approx(place, abs=1)
    bord = carte.position(carte.latent((-200, CARTE + 200)))
    assert 0 <= bord[0] < bord[1] < CARTE


def creer_controles(interact=True):
    """Placer les boutons sous l'image, loin du point."""
    return Controles(pygame.Rect(10, 505, 480, 30), interact=interact, gris=False)


def souris(genre, position):
    """Fabriquer un événement du bouton gauche."""
    return pygame.event.Event(genre, pos=position, button=1)


def cliquer(controles, position):
    """Presser et relâcher au même endroit."""
    controles.lire([souris(pygame.MOUSEBUTTONDOWN, position),
                    souris(pygame.MOUSEBUTTONUP, position)], POINT)


def tirer(controles, decalage=0):
    """Presser à côté du point, puis déplacer la souris sans relâcher."""
    depart = (POINT[0] + decalage, POINT[1])
    return controles.lire([souris(pygame.MOUSEBUTTONDOWN, depart),
                           souris(pygame.MOUSEMOTION, (350, 260))], POINT)


@pytest.mark.parametrize("decalage, attendu", [(14, (350, 260)), (16, None)])
def test_distance_de_saisie(decalage, attendu):
    """4. Attraper le point à 15 pixels au plus, et suspendre alors le jeu."""
    controles = creer_controles()
    assert tirer(controles, decalage) == attendu
    assert controles.jeu_en_cours == (attendu is None)
    controles.lire([souris(pygame.MOUSEBUTTONUP, (350, 260))], POINT)
    assert controles.jeu_en_cours


def test_sans_interact():
    """5. Laisser le point en place si le mode n'est pas demandé."""
    controles = creer_controles(interact=False)
    assert tirer(controles) is None
    assert controles.jeu_en_cours


def test_deplacer_en_pause():
    """6. Garder le jeu arrêté pendant et après le déplacement."""
    controles = creer_controles()
    cliquer(controles, controles.bouton_pause.center)
    assert tirer(controles) == (350, 260)
    controles.lire([souris(pygame.MOUSEBUTTONUP, (350, 260))], POINT)
    assert not controles.jeu_en_cours
    cliquer(controles, controles.bouton_pause.center)
    assert controles.jeu_en_cours


def test_bouton_gris():
    """7. Changer l'affichage à chaque clic sans arrêter le jeu."""
    controles = creer_controles()
    for attendu in (True, False):
        cliquer(controles, controles.bouton_gris.center)
        assert controles.gris is attendu
        assert controles.jeu_en_cours
