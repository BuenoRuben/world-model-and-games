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
    probabilite_opposees: float = 0.05
    probabilite_touche_supplementaire: float = 0.002
    touches_supplementaires: tuple[str, ...] = TOUCHES_SUPPLEMENTAIRES

    def __post_init__(self):
        """Refuser les probabilités hors de [0, 1] et les durées nulles."""
        if type(self.max_pas_maintien) is not int or self.max_pas_maintien < 1:
            raise ValueError("Durée de maintien entière et positive attendue")
        for valeur in (self.probabilite_opposees,
                       self.probabilite_touche_supplementaire):
            if type(valeur) not in (float, int) or not 0 <= valeur <= 1:
                raise ValueError("Probabilité attendue entre 0 et 1")


class Controleur:
    """Garder une direction quelques pas pour visiter aussi les bords."""

    def __init__(self, graine: int, parametres: Parametres):
        """Démarrer une partie sans direction en attente."""
        self.generateur = Random(graine)
        self.parametres = parametres
        self.pas_restants = 0
        self.fleches = []

    def _axe(self, paire: tuple[str, ...]) -> list[str]:
        """Choisir une direction, aucune, ou rarement les deux opposées."""
        if self.generateur.random() < self.parametres.probabilite_opposees:
            return list(paire)
        return self.generateur.choice(([], [paire[0]], [paire[1]]))

    def choisir_commande(self, jeu: Carre) -> list[str]:
        """Maintenir les flèches et tirer les touches sans effet à chaque pas."""
        p = self.parametres
        if self.pas_restants == 0:
            self.pas_restants = self.generateur.randint(1, p.max_pas_maintien)
            self.fleches = self._axe(FLECHES[:2]) + self._axe(FLECHES[2:])
        self.pas_restants -= 1
        return sorted(self.fleches + [
            touche for touche in p.touches_supplementaires
            if self.generateur.random() < p.probabilite_touche_supplementaire
        ])
