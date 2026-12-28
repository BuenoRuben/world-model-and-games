"""Appuyer au hasard sur espace pendant la collecte."""

from dataclasses import dataclass
from random import Random

from utils.clavier import touches_nommees

from .jeu import TOUCHE_RESET, Pendule

TOUCHES_SUPPLEMENTAIRES = tuple(sorted(touches_nommees() - {TOUCHE_RESET}))


@dataclass(frozen=True)
class Parametres:
    """Probabilités par pas et durée d'un appui sur espace."""

    probabilite_reset: float = 0.02
    max_pas_maintien: int = 3
    probabilite_touche_supplementaire: float = 0.002
    touches_supplementaires: tuple[str, ...] = TOUCHES_SUPPLEMENTAIRES

    def __post_init__(self):
        """Refuser les probabilités hors de [0, 1] et les durées nulles."""
        if type(self.max_pas_maintien) is not int or self.max_pas_maintien < 1:
            raise ValueError("Durée de maintien entière et positive attendue")
        for valeur in (self.probabilite_reset, self.probabilite_touche_supplementaire):
            if type(valeur) not in (float, int) or not 0 <= valeur <= 1:
                raise ValueError("Probabilité attendue entre 0 et 1")


class Controleur:
    """Remettre le pendule à zéro depuis des positions variées."""

    def __init__(self, graine: int, parametres: Parametres):
        """Démarrer une partie sans touche maintenue."""
        self.generateur = Random(graine)
        self.parametres = parametres
        self.pas_restants = 0

    def choisir_commande(self, jeu: Pendule) -> list[str]:
        """Tirer les touches sans effet à chaque pas et maintenir espace."""
        p = self.parametres
        touches = [touche for touche in p.touches_supplementaires
                   if self.generateur.random() < p.probabilite_touche_supplementaire]
        if self.pas_restants == 0 and self.generateur.random() < p.probabilite_reset:
            self.pas_restants = self.generateur.randint(1, p.max_pas_maintien)
        if self.pas_restants:
            self.pas_restants -= 1
            touches.append(TOUCHE_RESET)
        return sorted(touches)
