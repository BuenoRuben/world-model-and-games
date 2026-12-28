"""Jouer dans une fenêtre invisible avec un faux modèle."""

from pathlib import Path
from unittest.mock import patch

import pygame
import pytest
import torch

from environments.pong.jeu import Pong
from scripts.simuler import simuler
from utils import fenetre_simulation
from utils.simulation import Simulation

Z, S, E_AIGU = pygame.K_z, pygame.K_s, 233
FOCUS_PERDU = pygame.event.Event(pygame.WINDOWFOCUSLOST)
CROIX = pygame.event.Event(pygame.QUIT)
# Image de 64 x 48 agrandie dix fois : bouton centré en (320, 508).
DEPART = torch.zeros((1, 48, 64), dtype=torch.uint8)


class FausseSimulation:
    """Noter les touches reçues et renvoyer toujours la même image."""

    vocabulaire = ["down", "s", "up", "z"]

    def __init__(self, image=DEPART, pixel_max=1):
        """Choisir l'image prédite et la plage de pixels."""
        self.image = image
        self.pixel_min, self.pixel_max = 0, pixel_max
        self.touches = []

    def reinitialiser(self, image):
        """Répéter l'image de départ."""
        return image.repeat(2, 1, 1, 1)

    def step(self, touches):
        """Conserver les touches du pas."""
        self.touches.append(touches)
        return self.image


def appui(touche):
    """Presser une touche."""
    return pygame.event.Event(pygame.KEYDOWN, key=touche)


def relache(touche):
    """Relâcher une touche."""
    return pygame.event.Event(pygame.KEYUP, key=touche)


def clic(x, y):
    """Cliquer avec le bouton gauche."""
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, y))


@pytest.fixture
def jouer(monkeypatch):
    """Fournir les événements de chaque image, sans écran."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    def lancer(evenements, simulation=None):
        """Renvoyer les touches de chaque pas, une fois la fenêtre fermée."""
        simulation = simulation or FausseSimulation()
        # Une lecture de trop lèverait StopIteration.
        with patch.object(pygame.event, "get", side_effect=evenements):
            fenetre_simulation.jouer_simulation(simulation, DEPART, fps=1000)
        assert not pygame.display.get_init()
        return simulation.touches

    return lancer


def test_appui_bref(jouer):
    """1. Envoyer pendant un pas une touche déjà relâchée."""
    assert jouer([[appui(Z), relache(Z)], [], [CROIX]]) == [["z"], []]


def test_touche_maintenue(jouer):
    """2. Répéter la touche tant qu'elle reste enfoncée."""
    evenements = [[appui(S)], [], [], [relache(S)], [CROIX]]
    assert jouer(evenements) == [["s"], ["s"], ["s"], []]


def test_perte_du_focus(jouer):
    """3. Relâcher les touches quand la fenêtre passe à l'arrière-plan."""
    assert jouer([[appui(S)], [FOCUS_PERDU], [], [CROIX]]) == [["s"], [], []]


@pytest.mark.parametrize("fermeture", [
    clic(320, 508), appui(pygame.K_ESCAPE), CROIX,
], ids=["bouton", "echap", "croix"])
def test_quitter(jouer, fermeture):
    """4. Fermer sans jouer un pas de plus."""
    assert jouer([[], [appui(Z), fermeture], []]) == [[]]


def test_clic_hors_du_bouton(jouer):
    """5. Continuer après un clic dans l'image ou à côté du bouton."""
    assert jouer([[clic(320, 200)], [clic(100, 508)], [CROIX]]) == [[], []]


def test_touche_inconnue(jouer, capsys):
    """6. Garder les touches connues et signaler l'autre une seule fois."""
    noms = {Z: "z", E_AIGU: "é"}
    with patch.object(pygame.key, "name", side_effect=noms.get):
        assert jouer([[appui(E_AIGU), appui(Z)], [], [CROIX]]) == [["z"], ["z"]]
    assert capsys.readouterr().out.count("inconnue du modèle : é") == 1


def test_vrai_jeu_jamais_avance(tmp_path, monkeypatch):
    """7. Limiter le vrai jeu au dessin de l'image de départ."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    reference = Path(__file__).parent / "environments/pong/config.toml"
    chemin = tmp_path / "pipeline.toml"
    chemin.write_text(reference.read_text(encoding="utf-8").replace(
        "[experience]", '[experience]\njeu = "pong"\ndossier_resultats = "results"'
    ) + """
[dataset]
fraction_entrainement = 0.8
fraction_validation = 0.1
fraction_test = 0.1
""", encoding="utf-8")
    simulation = FausseSimulation()
    with (
        patch.object(Simulation, "charger", return_value=simulation),
        patch.object(pygame.event, "get", side_effect=[[], [], [], [CROIX]]),
        patch.object(simulation, "reinitialiser",
                     wraps=simulation.reinitialiser) as depart,
        patch.object(Pong, "rendre", autospec=True,
                     side_effect=Pong.rendre) as rendre,
        patch.object(Pong, "avancer") as avancer,
    ):
        simuler("modele", chemin)
    assert len(simulation.touches) == 3
    avancer.assert_not_called()
    # La création du jeu dessine aussi son historique initial.
    assert rendre.call_count == 2
    # Raquettes de 2 x 10 et balle de 2 x 2, soit 44 pixels allumés.
    assert depart.call_args.args[0].sum().item() == 44


def test_niveaux_de_gris(jouer):
    """8. Afficher 128 sur 255 en gris moyen."""
    couleurs = []
    rendre = fenetre_simulation.rendre

    def observer(ecran, image):
        """Lire la couleur affichée avant la fermeture."""
        rendre(ecran, image)
        couleurs.append(tuple(ecran.get_at((0, 0)))[:3])

    simulation = FausseSimulation(torch.full_like(DEPART, 128), pixel_max=255)
    with patch.object(fenetre_simulation, "rendre", observer):
        jouer([[], [CROIX]], simulation)
    assert couleurs == [(0, 0, 0), (128, 128, 128)]
