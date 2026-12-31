"""Vérifier la métrique sur un pixel qui avance dans une ligne de 5 cases."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from utils.custom.metrique_simulation_exacte import simulation_exacte


class Avance(nn.Module):
    """Avancer le pixel d'une case, sauf depuis la colonne bloquée."""

    def __init__(self, bloquee=None):
        """Garder un paramètre, qui indique à la métrique où calculer."""
        super().__init__()
        self.bloquee = bloquee
        self.poids = nn.Parameter(torch.zeros(1))
        # L'historique tient lieu de latent.
        self.autoencodeur = SimpleNamespace(encoder=lambda historique: historique)

    def predire(self, historique, commandes, memoire=None):
        """Partir de la dernière image et faire glisser la fenêtre."""
        image = historique[:, -1]
        suivante = image.roll(1, dims=-1)
        if self.bloquee is not None:
            reste = image[..., self.bloquee].flatten(1).any(1)
            suivante[reste] = image[reste]
        suivante = suivante[:, None]
        return torch.cat((historique[:, 1:], suivante), dim=1), suivante, None


def dataset(*longueurs):
    """Partir de la colonne 0 et avancer d'une case à chaque pas."""
    def lire_episode(episode):
        pas = longueurs[episode]
        # La ligne t de l'identité allume seulement la colonne t.
        images = np.eye(5, dtype=np.uint8)[:pas + 1].reshape(-1, 1, 1, 5)
        return images, [["right"]] * pas

    return SimpleNamespace(
        episodes=[{}] * len(longueurs), lire_episode=lire_episode,
        vocabulaire=["right"], pixel_min=0, pixel_max=1, longueur_historique=2,
    )


@pytest.mark.parametrize("bloquee, attendu", [(None, 1), (2, 2 / 4)],
                         ids=["parfait", "bloque"])
def test_simulation_dans_ses_propres_images(bloquee, attendu):
    """1. Bloqué en colonne 2, le modèle prédit 1, 2, 2, 2 au lieu de 1, 2, 3, 4.

    Repartir de la vraie image à chaque pas donnerait 3/4 : depuis la vraie
    colonne 3, il avancerait correctement.
    """
    assert simulation_exacte(Avance(bloquee), dataset(4), {}) == attendu


@pytest.mark.parametrize("limite, attendu", [(200, 4 / 6), (3, 4 / 5)])
def test_parties_de_longueurs_differentes(limite, attendu):
    """2. Compter chaque image une fois, dans la limite de pas_simulation.

    Le modèle bloqué a deux images justes dans chaque partie. Il y en a 2 + 4 au
    total, puis 2 + 3 avec la limite.
    """
    score = simulation_exacte(Avance(2), dataset(2, 4), {"pas_simulation": limite})
    assert score == pytest.approx(attendu)
