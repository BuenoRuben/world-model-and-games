"""Contrôler ce que la simulation donne au modèle et ce qu'elle en renvoie."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from utils.enregistrement import Enregistrement
from utils.simulation import Simulation, simuler_episode

TOUCHES = ["s", "up", "z"]


class FauxModele(torch.nn.Module):
    """Noter les entrées et calculer la sortie avec une fonction choisie."""

    def __init__(self, sortie, *, longueur=2, forme=(1, 1, 3)):
        """Déclarer les seules dimensions lues par la simulation."""
        super().__init__()
        self.poids = torch.nn.Parameter(torch.zeros(1))
        self.dynamique = SimpleNamespace(
            nombre_commandes=len(TOUCHES), longueur_historique=longueur
        )
        # L'historique tient lieu de latent.
        self.autoencodeur = SimpleNamespace(forme_image=forme, encoder=lambda h: h)
        self.sortie = sortie
        self.historiques = []
        self.commandes = []

    def forward(self, historique, commandes):
        """Conserver une copie des entrées avant de répondre."""
        self.historiques.append(historique[0].clone())
        self.commandes.append(commandes[0].tolist())
        return self.sortie(historique)

    def predire(self, historique, commandes, memoire=None):
        """Faire glisser la fenêtre comme le ferait un encodage séparé."""
        image = self(historique, commandes)
        image = image[:, None]
        return torch.cat((historique[:, 1:], image), dim=1), image, None


def constante(*pixels):
    """Prédire toujours la même image d'une ligne."""
    return lambda historique: torch.tensor([[[pixels]]], dtype=torch.float32)


def inverse(historique):
    """Répondre avec le négatif de la dernière image reçue."""
    return 1 - historique[:, -1]


def noire(forme=(1, 1, 3)):
    """Fabriquer une image de départ."""
    return torch.zeros(forme, dtype=torch.uint8)


def test_fenetre_glissante():
    """2. Remplacer la plus ancienne image, d'abord les copies du départ."""
    # Chaque prédiction ajoute 10 au pixel de la dernière image, F0 valant 0.
    modele = FauxModele(lambda h: h[:, -1] + 10 / 255, longueur=3, forme=(1, 1, 1))
    simulation = Simulation(modele, TOUCHES, 0, 255)
    simulation.reinitialiser(noire((1, 1, 1)))
    sorties = [simulation.step([]).item() for _ in range(4)]
    assert sorties == [10, 20, 30, 40]
    recus = [(h.flatten() * 255).round().int().tolist() for h in modele.historiques]
    assert recus == [[0, 0, 0], [0, 0, 10], [0, 10, 20], [10, 20, 30]]


def test_arrondi_binaire():
    """3. Donner un pixel allumé dès 0,5 et borner les sorties trop grandes."""
    modele = FauxModele(constante(0.49, 0.5, 1.2))
    simulation = Simulation(modele, TOUCHES)
    simulation.reinitialiser(noire())
    image = simulation.step([])
    assert image.dtype == torch.uint8
    assert image.flatten().tolist() == [0, 1, 1]
    simulation.step([])
    assert modele.historiques[1][-1].flatten().tolist() == [0, 1, 1]


def test_arrondi_255_niveaux():
    """4. Arrondir au niveau le plus proche et réinjecter la valeur arrondie."""
    modele = FauxModele(constante(0.5, 0.5, 0.5))
    simulation = Simulation(modele, TOUCHES, 0, 255)
    simulation.reinitialiser(noire())
    assert simulation.step([]).flatten().tolist() == [128, 128, 128]
    simulation.step([])
    attendu = torch.full((1, 1, 3), 128 / 255)
    torch.testing.assert_close(modele.historiques[1][-1], attendu)


def test_ordre_des_touches():
    """5. Suivre l'ordre appris, quel que soit l'ordre des touches pressées."""
    modele = FauxModele(inverse)
    simulation = Simulation(modele, TOUCHES)
    simulation.reinitialiser(noire())
    for touches in (["z", "up"], ["s"], []):
        simulation.step(touches)
    assert modele.commandes == [[0, 1, 1], [1, 0, 0], [0, 0, 0]]


def test_touche_inconnue():
    """6. Nommer la touche que le modèle n'a pas apprise."""
    simulation = Simulation(FauxModele(inverse), TOUCHES)
    simulation.reinitialiser(noire())
    with pytest.raises(ValueError, match="inconnues.*x"):
        simulation.step(["z", "x"])


def test_step_sans_depart():
    """7. Expliquer qu'il manque l'image de départ."""
    simulation = Simulation(FauxModele(inverse), TOUCHES)
    with pytest.raises(RuntimeError, match="reinitialiser"):
        simulation.step([])


@pytest.fixture
def simuler(tmp_path):
    """Écrire des matchs par partition et les simuler avec un faux modèle."""
    def preparer(partitions):
        """Recevoir les images de chaque match, sans touche pressée."""
        dossier = tmp_path / "demo/datasets/essai"
        (dossier / "commandes").mkdir(parents=True)
        lignes = {"entrainement": [], "validation": [], "test": []}
        for split, matchs in partitions.items():
            for images in matchs:
                pas = len(images) - 1
                fichier = Enregistrement("demo", {}, 1, [[]] * pas, images).sauvegarder(
                    tmp_path / "collecte"
                ).name
                np.savez_compressed(dossier / "commandes" / fichier,
                                    commandes=np.zeros((pas, 3), dtype=np.bool_))
                lignes[split].append(dict(fichier=fichier, graine=1, transitions=pas))
        meta = dict(version=2, collecte="../../../collecte", jeu="demo",
                    longueur_historique=2, touches=TOUCHES, forme_image=[1, 1, 3],
                    pixel_min=0, pixel_max=1, partitions=lignes)
        (dossier / "partitions.json").write_text(json.dumps(meta), encoding="utf-8")

    def lancer(**choix):
        """Remplacer seulement la lecture des poids."""
        meta = dict(vocabulaire=TOUCHES, pixel_min=0, pixel_max=1, dataset="essai")
        with patch("utils.simulation.charger_world_model",
                   return_value=(FauxModele(inverse), meta)):
            return simuler_episode("demo", "modele", donnees=tmp_path, **choix)

    return SimpleNamespace(preparer=preparer, lancer=lancer)


def match(depart, suite, pas=4):
    """Répéter la même vraie image après le départ."""
    images = [depart] + [suite] * pas
    return np.array(images, dtype=np.uint8).reshape(pas + 1, 1, 1, 3)


def test_vraies_images_non_lues(simuler):
    """8. Simuler pareil deux matchs qui ne partagent que le départ."""
    depart = [0, 1, 0]
    simuler.preparer({"test": [match(depart, [0, 0, 0]), match(depart, [1, 1, 1])]})
    reelles_a, simulees_a = simuler.lancer(episode=0)
    reelles_b, simulees_b = simuler.lancer(episode=1)
    assert not np.array_equal(reelles_a, reelles_b)
    np.testing.assert_array_equal(simulees_a, simulees_b)
    # Le faux modèle inverse sa propre image à chaque pas.
    attendu = [[0, 1, 0], [1, 0, 1]] * 2 + [[0, 1, 0]]
    assert simulees_a.reshape(5, 3).tolist() == attendu


def test_match_par_defaut(simuler):
    """9. Prendre le premier match du test et simuler chacun de ses pas."""
    premier = match([0, 0, 1], [1, 1, 0], pas=3)
    simuler.preparer({
        "entrainement": [match([1, 0, 0], [0, 0, 0])],
        "validation": [match([0, 1, 0], [0, 0, 0])],
        "test": [premier, match([1, 1, 1], [0, 0, 0])],
    })
    reelles, simulees = simuler.lancer()
    np.testing.assert_array_equal(reelles, premier)
    assert simulees.shape == (4, 1, 1, 3)
    assert simulees.dtype == np.uint8
    np.testing.assert_array_equal(simulees[0], premier[0])
