"""Vérifier les déplacements du carré, ses bords et sa collecte."""

from types import SimpleNamespace

import pytest
import torch

from environments.carre.controleur import Controleur, Parametres
from environments.carre.jeu import Regles, creer_jeu
from models.world_model import WorldModel
from utils.config import ENVIRONNEMENTS, charger_config
from .fabrique import fabriquer_jeu


@pytest.fixture
def jeu():
    """Partir du centre d'une image de 20 x 20 avec un carré d'un pixel."""
    return fabriquer_jeu()


def test_depart_au_centre(jeu):
    """Allumer le seul pixel de la ligne 9 et de la colonne 9."""
    assert jeu.rendre().nonzero().tolist() == [[0, 9, 9]]


@pytest.mark.parametrize("touches, ligne, colonne", [
    (["left"], 9, 8), (["right"], 9, 10), (["up"], 8, 9), (["down"], 10, 9),
    (["up", "right"], 8, 10), (["left", "right"], 9, 9), (["x"], 9, 9), ([], 9, 9),
], ids=["gauche", "droite", "haut", "bas", "diagonale", "opposees", "autre", "rien"])
def test_deplacement(jeu, touches, ligne, colonne):
    """Avancer d'un pixel par axe, sauf pour deux flèches opposées."""
    image, _ = jeu.avancer(touches)
    assert image.nonzero().tolist() == [[0, ligne, colonne]]


@pytest.mark.parametrize("touches, coin", [
    (["left", "up"], [0, 0, 0]), (["right", "down"], [0, 19, 19]),
], ids=["haut_gauche", "bas_droite"])
def test_bords(jeu, touches, coin):
    """S'arrêter dans le coin sans sortir ni réapparaître en face."""
    for _ in range(25):
        image, _ = jeu.avancer(touches)
    assert image.nonzero().tolist() == [coin]


def test_taille_du_carre(jeu):
    """Accepter 19 pixels, mais pas un carré qui remplit ou dépasse l'image."""
    reglages = vars(jeu.regles)
    assert Regles(**reglages | {"cote": 19}).cote == 19
    for cote in (0, 20, 25):
        with pytest.raises(ValueError):
            Regles(**reglages | {"cote": cote})


def test_attraction_vers_le_centre(jeu):
    """Contre deux bords, une attraction de 1 ramène toujours vers le centre."""
    parametres = Parametres(attraction_centre=1, probabilite_opposees=0,
                            probabilite_touche_supplementaire=0)
    jeu.x, jeu.y = 0, 19
    for graine in range(50):
        assert Controleur(graine, parametres).choisir_commande(jeu) == ["right", "up"]


def test_bords_encore_visites(jeu):
    """Avec 0,7, aller parfois au bord sans y passer la majorité du temps."""
    parametres = Parametres(attraction_centre=0.7)
    au_bord = total = 0
    for graine in range(20):
        jeu.reinitialiser()
        controleur = Controleur(graine, parametres)
        termine = False
        while not termine:
            _, termine = jeu.avancer(controleur.choisir_commande(jeu))
            au_bord += jeu.x in (0, 19) or jeu.y in (0, 19)
            total += 1
    assert 0.05 < au_bord / total < 0.35


def test_image_10_x_10():
    """Le jeu et le modèle de pipeline-10x10.toml gardent la même taille d'image."""
    config = charger_config(ENVIRONNEMENTS / "carre/pipeline-10x10.toml")
    jeu = creer_jeu(config["jeux"]["carre"], 42)
    for _ in range(12):
        image, _ = jeu.avancer(["right", "down"])
    # Le dernier pixel d'une image de 10 x 10 est à la ligne 9 et la colonne 9.
    assert image.shape == (1, 10, 10)
    assert image.nonzero().tolist() == [[0, 9, 9]]

    dataset = SimpleNamespace(longueur_historique=1, forme_image=tuple(image.shape),
                              vocabulaire=["left", "right", "up", "down"])
    modele = WorldModel.depuis_config(config, dataset).eval()
    prediction = modele(image.float()[None, None], torch.zeros(1, 4))
    assert prediction.shape == (1, 1, 10, 10)
