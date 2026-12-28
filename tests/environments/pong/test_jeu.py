"""Vérifier le déroulement d'un match et son redémarrage."""

from dataclasses import replace

import pytest
import torch

from environments.pong.physique import Balle
from .fabrique import fabriquer_jeu


def test_match_reproductible(jeu):
    """Comparer aussi les images après le service, quand la direction est visible."""
    autre = fabriquer_jeu()
    assert torch.equal(jeu.reinitialiser(42), autre.reinitialiser(42))
    for touches in ([], ["z"], ["z", "up"], ["s"], []):
        image, termine = jeu.avancer(touches)
        autre_image, autre_termine = autre.avancer(touches)
        assert torch.equal(image, autre_image)
        assert termine == autre_termine


def test_premier_service_a_gauche(jeu):
    """Partir de la colonne 31 vers la 30, quelle que soit la graine."""
    for graine in range(20):
        jeu.reinitialiser(graine)
        jeu.avancer([])
        assert jeu.balle.x == 30


@pytest.mark.parametrize("x, dx, score, colonne", [
    (58, 1, [1, 0], 1),
    (4, -1, [0, 1], 62),
], ids=["gauche_marque", "droite_marque"])
def test_point_et_service(jeu, x, dx, score, colonne):
    """Afficher le point immédiatement et servir vers le joueur qui marque."""
    jeu.balle = Balle(x=x, y=10, dx=dx, dy=1)
    image, termine = jeu.avancer([])
    assert jeu.scores == score
    assert not termine
    # Une barre verticale de quatre pixels blancs, lignes 1 à 4 incluses.
    premiere_barre_score = image[0, 1:5, colonne]
    assert premiere_barre_score.sum().item() == 4
    # Centre du terrain, sans les six lignes du score, pour une balle 2 x 2.
    assert (jeu.balle.x, jeu.balle.y) == (31, 26)
    assert jeu.balle.dx == -dx


def test_point_gagnant(jeu):
    """Conserver le score final et empêcher un pas de plus après le match."""
    jeu.scores = [2, 1]
    jeu.balle = Balle(x=58, y=10, dx=1, dy=1)
    image, termine = jeu.avancer([])
    assert termine
    assert jeu.scores == [3, 1]
    assert (jeu.balle.x, jeu.balle.y) != (31, 26)
    # Trois barres à gauche et une à droite dans les six lignes du score.
    score_attendu = torch.zeros((1, 6, 64), dtype=torch.uint8)
    score_attendu[0, 1:5, [1, 3, 5, 62]] = 1
    bande_score = image[:, :6, :]
    assert torch.equal(bande_score, score_attendu)
    with pytest.raises(RuntimeError, match="reinitialiser"):
        jeu.avancer([])


def test_reinitialisation_apres_match(jeu):
    """Effacer le score et recentrer les objets avant de pouvoir rejouer."""
    jeu.scores = [2, 1]
    jeu.balle = Balle(x=58, y=10, dx=1, dy=1)
    _, termine = jeu.avancer(["s", "up"])
    assert termine
    historique = jeu.reinitialiser(graine=42)
    assert jeu.scores == [0, 0]
    assert jeu.raquettes == [22, 22]
    assert (jeu.balle.x, jeu.balle.y) == (31, 26)
    assert not jeu.termine
    assert historique.shape == (2, 1, 48, 64)
    assert all(torch.equal(image, jeu.rendre()) for image in historique)
    assert not jeu.avancer([])[1]


def test_limite_pas_match(jeu):
    """Arrêter le match avant le premier point et réarmer la limite au redémarrage."""
    jeu.regles = replace(jeu.regles, max_pas_episode=5)
    for _ in range(4):
        assert not jeu.avancer([])[1]
    image, termine = jeu.avancer([])
    assert termine
    assert jeu.scores == [0, 0]
    assert torch.equal(image, jeu.rendre())
    with pytest.raises(RuntimeError, match="reinitialiser"):
        jeu.avancer([])
    jeu.reinitialiser()
    assert not jeu.avancer([])[1]
