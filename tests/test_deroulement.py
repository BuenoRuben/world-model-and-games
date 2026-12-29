"""Vérifier d'où part chaque pas de simulation, sur des images d'un seul pixel."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from models.autoencoders import AutoencodeurConvolutif
from models.dynamiques import MLP
from models.world_model import WorldModel
from utils.custom.metrique_simulation_exacte import simulation_exacte
from utils.simulation import Simulation


def creer_modele(poids, biais, encodage="conjoint", longueur=1):
    """Recopier les pixels dans le latent et calculer poids × entrées + biais."""
    dimension = len(biais)
    bloc = dict(canaux=[], kernel_size=[], stride=[], padding=[], activation=[])
    ae = AutoencodeurConvolutif((1, 1, 1), dict(
        architecture="conv", encodage=encodage, dimension_latente=dimension,
        encodeur=bloc, decodeur=bloc,
    ), longueur)
    dynamique = MLP(dimension, longueur, 1, encodage, dict(
        architecture="mlp", mlp=dict(dimensions_cachees=[], activation=[])))
    with torch.no_grad():
        for couche in (ae.encodeur[-2], ae.decodeur[0]):
            nn.init.eye_(couche.weight)
            nn.init.zeros_(couche.bias)
        dynamique.reseau[0].weight.copy_(torch.tensor(poids))
        dynamique.reseau[0].bias.copy_(torch.tensor(biais))
    return WorldModel(ae, dynamique)


def avance(**reglages):
    """Avancer de 0,4 niveau par pas. Un pixel va de 0 à 10, donc de 0 à 1 normalisé."""
    return Simulation(creer_modele([[1., 0.]], [0.04]), ["x"], 0, 10, **reglages)


def pixel(valeur):
    """Fabriquer une image de départ."""
    return torch.full((1, 1, 1), valeur, dtype=torch.uint8)


@pytest.mark.parametrize("pas_latents, attendu", [
    (0, [0, 0, 0, 0, 0, 0]),
    # 0,4 et 0,8, puis on repart de l'image 1 : 1,4 et 1,8, puis de l'image 2.
    (1, [0, 1, 1, 2, 2, 3]),
    # 0,4, 0,8, 1,2, 1,6, 2,0 et 2,4.
    (-1, [0, 1, 1, 2, 2, 2]),
])
def test_arrondi_selon_pas_latents(pas_latents, attendu):
    """1. Un arrondi à chaque pas efface le mouvement, sinon il s'accumule."""
    simulation = avance(pas_latents=pas_latents)
    simulation.reinitialiser(pixel(0))
    assert [simulation.step([]).item() for _ in range(6)] == attendu


def test_passages_par_l_encodeur(monkeypatch):
    """2. Avec 2 pas dans le latent, encoder aux pas 1, 4 et 7 seulement."""
    simulation = avance(pas_latents=2)
    autoencodeur = simulation.modele.autoencodeur
    original, encodes = autoencodeur.encoder, []
    pas = 0

    def encoder(images):
        encodes.append(pas)
        return original(images)

    monkeypatch.setattr(autoencodeur, "encoder", encoder)
    simulation.reinitialiser(pixel(0))
    for pas in range(1, 8):
        simulation.step([])
    assert encodes == [1, 4, 7]


def test_fenetre_de_latents_en_separe():
    """3. Garder les deux derniers latents, du plus ancien au plus récent."""
    # Prédire le latent le plus récent + 0,04, sans tenir compte de l'ancien.
    modele = creer_modele([[0., 1., 0.]], [0.04], "separe", longueur=2)
    recus = []
    modele.dynamique.register_forward_pre_hook(
        lambda _, entrees: recus.append(entrees[0].flatten().tolist()))
    simulation = Simulation(modele, ["x"], 0, 10, pas_latents=-1)
    simulation.reinitialiser(pixel(0))
    for _ in range(3):
        simulation.step([])
    assert recus == [pytest.approx([0, 0]), pytest.approx([0, 0.04]),
                     pytest.approx([0.04, 0.08])]


def test_nouveau_depart():
    """4. Oublier les latents de la partie précédente."""
    simulation = avance(pas_latents=-1)
    simulation.reinitialiser(pixel(0))
    for _ in range(4):
        simulation.step([])
    simulation.reinitialiser(pixel(5))
    assert simulation.latent.item() == pytest.approx(0.5)
    # 5,4 puis 5,8.
    assert [simulation.step([]).item() for _ in range(2)] == [5, 6]


@pytest.mark.parametrize("pas_latents, justes", [(0, 2), (1, 7), (-1, 7)])
def test_metrique_et_simulation(pas_latents, justes):
    """5. Noter exactement les images que voit le joueur."""
    # Vraies images de deux parties, de 6 et 3 pas.
    parties = [[0, 0, 1, 1, 2, 2, 9], [0, 0, 1, 9]]
    dataset = SimpleNamespace(
        episodes=[{}, {}], vocabulaire=["x"], pixel_min=0, pixel_max=10,
        longueur_historique=1, lire_episode=lambda e: (
            np.array(parties[e], dtype=np.uint8).reshape(-1, 1, 1, 1),
            [[]] * (len(parties[e]) - 1)),
    )
    simulation = avance(pas_latents=pas_latents)
    vues = 0
    for reelles in parties:
        simulation.reinitialiser(pixel(reelles[0]))
        vues += sum(simulation.step([]).item() == reelle for reelle in reelles[1:])
    score = simulation_exacte(simulation.modele, dataset, {"pas_latents": pas_latents})
    assert vues == justes
    assert score == pytest.approx(justes / 9)


@pytest.mark.parametrize("pas_latents", [-2, 1.5])
def test_pas_latents_impossible(pas_latents):
    """6. Exiger un entier au moins égal à -1."""
    with pytest.raises(ValueError, match="pas_latents"):
        avance(pas_latents=pas_latents)


@pytest.mark.parametrize("fenetre_decodee, attendu", [(False, [0, 3]), (True, [9, 3])])
def test_fenetre_decodee(fenetre_decodee, attendu):
    """7. Garder les images déjà prédites ou reprendre toutes celles du latent."""
    # Le latent prédit vaut toujours (0,9, 0,3) : l'image ancienne redonnée est 9
    # alors que la vraie image de départ était 0. La nouvelle est 3.
    modele = creer_modele([[0., 0., 0.]] * 2, [0.9, 0.3], longueur=2)
    simulation = Simulation(modele, ["x"], 0, 10, fenetre_decodee=fenetre_decodee)
    simulation.reinitialiser(pixel(0))
    assert simulation.step([]).item() == 3
    assert simulation.historique.flatten().tolist() == attendu
    assert (10 * simulation.latent).tolist() == pytest.approx(attendu)
