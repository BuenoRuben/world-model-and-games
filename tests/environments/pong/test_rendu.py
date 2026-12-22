"""Vérifier les pixels du terrain et du score."""

import torch


def test_pixels_blancs_initiaux(jeu):
    """Compter les objets sur l'image de départ à 0-0."""
    image = jeu.rendre()
    # Objet               Dimensions     Pixels blancs
    # Raquette gauche       2 x 10            20
    # Raquette droite       2 x 10            20
    # Balle                 2 x  2             4
    # Score à 0-0                              0
    # Total                                   44
    # Les lignes 0 à 5 sont réservées au score. À 0-0, aucune barre blanche.
    bande_score = image[:, :6, :]
    assert bande_score.count_nonzero().item() == 0
    assert (image == 1).sum().item() == 44


def test_barres_score(jeu):
    """Afficher deux barres à gauche et une à droite sans changer le terrain."""
    avant = jeu.rendre().clone()
    jeu.scores = [2, 1]
    apres = jeu.rendre()
    score_attendu = torch.zeros((1, 6, 64), dtype=torch.uint8)
    # Barres sur les lignes 1 à 4, deux à gauche (1, 3) et une à droite (62).
    score_attendu[0, 1:5, [1, 3, 62]] = 1
    bande_score, terrain = apres[:, :6, :], apres[:, 6:, :]
    assert torch.equal(bande_score, score_attendu)
    assert torch.equal(terrain, avant[:, 6:, :])


def test_image_precedente_intacte(jeu):
    """Une commande doit modifier l'image suivante sans réécrire la précédente."""
    precedent = jeu.rendre()
    instantane = precedent.clone()
    courant, _ = jeu.avancer(["z"])
    assert torch.equal(precedent, instantane)
    assert not torch.equal(courant, instantane)
