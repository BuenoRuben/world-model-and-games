"""Regarder le pendule et le remettre à zéro avec espace."""

from sys import maxsize

from utils.fenetre_jeu import jouer_partie

from .jeu import Pendule, Regles


def jouer(config: dict, *, enregistrer: bool = False) -> None:
    """Balancer sans fin, sauf si la partie doit être enregistrée."""
    reglages = config["jeux"]["pendule"]
    if not enregistrer:
        reglages = reglages | {"max_pas_episode": maxsize}
    jeu = Pendule(Regles(**reglages))
    jouer_partie(jeu, "Pendule", config, fps=jeu.regles.fps,
                 echelle=jeu.regles.echelle, enregistrer=enregistrer)
