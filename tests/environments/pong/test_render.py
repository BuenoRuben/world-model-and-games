"""Vérifier les pixels du terrain et du score."""

import torch


def test_initial_white_pixels(game):
    """Compter les objets sur l'image de départ à 0-0."""
    frame = game.render()
    # Objet               Dimensions     Pixels blancs
    # Raquette gauche       2 x 10            20
    # Raquette droite       2 x 10            20
    # Balle                 2 x  2             4
    # Score à 0-0                              0
    # Total                                   44
    # Les lignes 0 à 5 sont réservées au score. À 0-0, aucune barre blanche.
    score_band = frame[:, :6, :]
    assert score_band.count_nonzero().item() == 0
    assert (frame == 1).sum().item() == 44


def test_score_bars(game):
    """Afficher deux barres à gauche et une à droite sans changer le terrain."""
    before = game.render().clone()
    game.scores = [2, 1]
    after = game.render()
    expected_score = torch.zeros((1, 6, 64), dtype=torch.uint8)
    # Barres sur les lignes 1 à 4, deux à gauche (1, 3) et une à droite (62).
    expected_score[0, 1:5, [1, 3, 62]] = 1
    score_band, playfield = after[:, :6, :], after[:, 6:, :]
    assert torch.equal(score_band, expected_score)
    assert torch.equal(playfield, before[:, 6:, :])


def test_previous_frame_stays_intact(game):
    """Une commande doit modifier l'image suivante sans réécrire la précédente."""
    previous = game.render()
    snapshot = previous.clone()
    current, _ = game.step(["z"])
    assert torch.equal(previous, snapshot)
    assert not torch.equal(current, snapshot)
