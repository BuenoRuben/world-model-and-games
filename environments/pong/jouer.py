"""Jouer à deux à partir des mêmes images que le modèle."""

from utils.fenetre_jeu import jouer_partie

from .jeu import Pong


def jouer(config: dict, *, enregistrer: bool = False) -> None:
    """Lancer un match et conserver le score final jusqu'à la fermeture."""
    jeu = Pong(config)
    jouer_partie(jeu, "Traverse", config, fps=jeu.regles.fps,
                 echelle=jeu.regles.echelle, enregistrer=enregistrer)
