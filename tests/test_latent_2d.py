"""Réserver la carte du latent aux modèles à deux dimensions."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from utils.latent_2d import visualiser


@pytest.mark.parametrize("dimension", [1, 3])
def test_autre_dimension_refusee(dimension):
    """Nommer la dimension reçue avant d'ouvrir une fenêtre."""
    modele = SimpleNamespace(dynamique=SimpleNamespace(dimension_latente=dimension))
    with (patch("utils.latent_2d.charger_world_model", return_value=(modele, {})),
          patch("pygame.display.set_mode") as fenetre,
          pytest.raises(ValueError, match=f"2 dimensions, ici {dimension}")):
        visualiser("demo", "modele")
    fenetre.assert_not_called()
