"""Promener le carré au hasard pendant la collecte."""

from dataclasses import dataclass
from random import Random

from utils.clavier import touches_nommees

from .jeu import FLECHES, Carre

TOUCHES_SUPPLEMENTAIRES = tuple(sorted(touches_nommees().difference(FLECHES)))


@dataclass(frozen=True)
class Parametres:
    """Durée des déplacements et probabilités par tirage."""

    max_pas_maintien: int = 10
    probabilite_pause: float = 0.0
    max_pas_pause: int = 20
    attraction_centre: float = 0.0
    probabilite_opposees: float = 0.05
    probabilite_touche_supplementaire: float = 0.002
    touches_supplementaires: tuple[str, ...] = TOUCHES_SUPPLEMENTAIRES

    def __post_init__(self):
        """Refuser les probabilités hors de [0, 1] et les durées nulles."""
        for duree in (self.max_pas_maintien, self.max_pas_pause):
            if type(duree) is not int or duree < 1:
                raise ValueError("Durée entière et positive attendue")
        for valeur in (self.probabilite_pause, self.attraction_centre,
                       self.probabilite_opposees,
                       self.probabilite_touche_supplementaire):
            if type(valeur) not in (float, int) or not 0 <= valeur <= 1:
                raise ValueError("Probabilité attendue entre 0 et 1")


class Controleur:
    """Garder une direction quelques pas, ou faire une pause sans flèche."""

    def __init__(self, graine: int, parametres: Parametres):
        """Démarrer une partie sans direction en attente."""
        self.generateur = Random(graine)
        self.parametres = parametres
        self.pas_restants = 0
        self.fleches = []

    def _axe(self, paire: tuple[str, ...], position: int, maximum: int) -> list[str]:
        """Choisir une direction, aucune, ou rarement les deux opposées.

        L'attraction croît avec la distance au centre : nulle au milieu, elle
        vaut `attraction_centre` contre un bord.
        """
        if self.generateur.random() < self.parametres.probabilite_opposees:
            return list(paire)
        ecart = 2 * position / maximum - 1
        if self.generateur.random() < self.parametres.attraction_centre * abs(ecart):
            return [paire[0] if ecart > 0 else paire[1]]
        return self.generateur.choice(([], [paire[0]], [paire[1]]))

    def _tirer(self, jeu: Carre) -> None:
        """Choisir une pause ou de nouvelles directions, et leur durée."""
        p = self.parametres
        # À 0, ne rien tirer : une même graine redonne les parties sans pause.
        if p.probabilite_pause and self.generateur.random() < p.probabilite_pause:
            self.pas_restants = self.generateur.randint(1, p.max_pas_pause)
            self.fleches = []
            return
        self.pas_restants = self.generateur.randint(1, p.max_pas_maintien)
        cote = jeu.regles.cote
        self.fleches = (self._axe(FLECHES[:2], jeu.x, jeu.largeur - cote)
                        + self._axe(FLECHES[2:], jeu.y, jeu.hauteur - cote))

    def choisir_commande(self, jeu: Carre) -> list[str]:
        """Maintenir les flèches et tirer les touches sans effet à chaque pas."""
        p = self.parametres
        if self.pas_restants == 0:
            self._tirer(jeu)
        self.pas_restants -= 1
        return sorted(self.fleches + [
            touche for touche in p.touches_supplementaires
            if self.generateur.random() < p.probabilite_touche_supplementaire
        ])
