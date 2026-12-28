"""Déplacer le carré avec les flèches."""

from sys import maxsize

from utils.fenetre_jeu import jouer_partie

from .jeu import Carre, Regles


def jouer(config: dict, *, enregistrer: bool = False) -> None:
    """Jouer sans fin, sauf si la partie doit être enregistrée."""
    reglages = config["jeux"]["carre"]
    if not enregistrer:
        reglages = reglages | {"max_pas_episode": maxsize}
    jeu = Carre(Regles(**reglages))
    jouer_partie(jeu, "Carré", config, fps=jeu.regles.fps,
                 echelle=jeu.regles.echelle, enregistrer=enregistrer)
