"""Vérifier les cartes du latent et de la mémoire, sans ouvrir de vraie fenêtre."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pygame
import pytest
import torch

from environments.pendule.jeu import creer_jeu
from models.autoencoders import AutoencodeurConvolutif
from models.dynamiques import MLP, Dynamique
from models.world_model import WorldModel
from utils.custom.rnn import GRU
from utils.custom.transformer import Transformer
from utils.latent_2d import BANDEAU, CARTE, fleche, visualiser

REGLAGES = dict(largeur=16, hauteur=12, fps=10, echelle=1, longueur_tige=8,
                rayon_boule=2, amplitude_degres=45, periode=8, max_pas_episode=20)


def creer_mlp(encodage):
    """Construire une projection directe pour 3 images et 2 valeurs de latent."""
    return MLP(2, 3, 1, encodage, dict(
        architecture="mlp", mlp=dict(dimensions_cachees=[], activation=[])))


@pytest.mark.parametrize("dimension", [1, 3])
def test_autre_dimension_refusee(dimension):
    """Nommer la dimension reçue avant d'ouvrir une fenêtre."""
    modele = SimpleNamespace(dynamique=SimpleNamespace(dimension_latente=dimension))
    with (patch("utils.latent_2d.charger_world_model", return_value=(modele, {})),
          patch("pygame.display.set_mode") as fenetre,
          pytest.raises(ValueError, match=f"2 dimensions, ici {dimension}")):
        visualiser("demo", "modele")
    fenetre.assert_not_called()


@pytest.mark.parametrize("dynamique, latents, attendus", [
    (creer_mlp("conjoint"), [5., 6.], [[5., 6.]]),
    (creer_mlp("separe"), [[1., 2.], [3., 4.], [5., 6.]],
     [[1., 2.], [3., 4.], [5., 6.]]),
    (GRU(2, 3, 1, "separe"), [[1., 2.], [3., 4.], [5., 6.]],
     [[1., 2.], [3., 4.], [5., 6.]]),
], ids=["mlp-conjoint", "mlp-separe", "gru"])
def test_latents_visibles(dynamique, latents, attendus):
    """1. Donner un point par fenêtre ou par image, du plus ancien au plus récent."""
    points = dynamique.latents_visibles(torch.tensor([latents]))
    assert points.tolist() == [attendus]


def test_latents_visibles_obligatoires():
    """2. Refuser une dynamique que la carte ne saurait pas dessiner."""
    class SansPoints(Dynamique):
        """Oublier volontairement latents_visibles."""

        def _calculer(self, latents, commandes):
            return latents

    with pytest.raises(TypeError, match="latents_visibles"):
        SansPoints(2, 1, 1, "conjoint")


@pytest.mark.parametrize("dynamique, erreur", [
    (creer_mlp("separe"), "dynamique séquentielle.*ici MLP"),
    (GRU(2, 3, 1, "separe", memoire=3), "2 valeurs, ici 3"),
    (Transformer(2, 3, 1, "separe"), "avec une mémoire.*ici Transformer"),
], ids=["mlp", "memoire-3", "transformer"])
def test_memoire_refusee(dynamique, erreur):
    """3. Expliquer le refus de --memoire avant d'ouvrir une fenêtre."""
    modele = SimpleNamespace(dynamique=dynamique)
    with (patch("utils.latent_2d.charger_world_model", return_value=(modele, {})),
          patch("pygame.display.set_mode") as fenetre,
          pytest.raises(ValueError, match=erreur)):
        visualiser("demo", "modele", memoire=True)
    fenetre.assert_not_called()


@pytest.mark.parametrize("arrivee, visible", [((80, 50), True), ((20, 50), False)])
def test_fleche(arrivee, visible):
    """4. Tracer la flèche, sauf entre deux points confondus."""
    image = pygame.Surface((100, 100))
    fleche(image, (20, 50), arrivee)
    assert bool(pygame.surfarray.array3d(image).any()) is visible


@pytest.mark.parametrize("classe, parametres, memoire, cartes", [
    (GRU, {"dimension": 8, "memoire": 2}, False, 1),
    (GRU, {"dimension": 8, "memoire": 2}, True, 2),
    (Transformer, {"dimension": 8}, False, 1),
])
def test_fenetre_complete(monkeypatch, tmp_path, classe, parametres, memoire, cartes):
    """5. Jouer 5 pas et dessiner chaque carte demandée."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    torch.manual_seed(0)
    bloc = dict(canaux=[], kernel_size=[], stride=[], padding=[], activation=[])
    ae = AutoencodeurConvolutif((1, 12, 16), dict(
        architecture="conv", encodage="separe", dimension_latente=2,
        encodeur=bloc, decodeur=bloc,
    ), 2)
    modele = WorldModel(ae, classe(2, 2, 1, "separe", **parametres))
    jeu = creer_jeu(REGLAGES, 0)
    images = torch.stack([jeu.rendre(), *(jeu.avancer([])[0] for _ in range(10))])
    # Fenêtres de 2 images successives, comme les fournit le dataset.
    fenetres = torch.stack((images[:-1], images[1:]), dim=1).float()
    dataset = SimpleNamespace(
        episodes=[{"fichier": "match"}], collecte=tmp_path, forme_image=(1, 12, 16),
        historiques_episode=lambda episode: fenetres,
    )
    meta = dict(vocabulaire=["space"], pixel_min=0, pixel_max=1, dataset="demo")
    match = SimpleNamespace(reglages=REGLAGES, graine=0)
    appels, captures = [], []

    def evenements():
        """Laisser passer 5 pas, capturer la fenêtre, puis la fermer."""
        appels.append(None)
        if len(appels) <= 5:
            return []
        captures.append(pygame.surfarray.array3d(pygame.display.get_surface()))
        return [pygame.event.Event(pygame.QUIT)]

    monkeypatch.setattr("pygame.event.get", evenements)
    with (patch("utils.latent_2d.charger_world_model", return_value=(modele, meta)),
          patch("utils.latent_2d.DatasetEpisodes", return_value=dataset),
          patch("utils.latent_2d.charger", return_value=match)):
        visualiser("pendule", "modele", memoire=memoire, fps=1000)
    # L'image de 16 pixels est agrandie 500 // 16 = 31 fois.
    gauche = 16 * 31
    assert captures[0].shape == (gauche + cartes * CARTE, CARTE + BANDEAU, 3)
    for numero in range(cartes):
        debut = gauche + numero * CARTE
        carte = captures[0][debut:debut + CARTE, :CARTE]
        # Seul le cercle du point courant et sa flèche sont blancs.
        assert np.all(carte == 255, axis=2).any()
