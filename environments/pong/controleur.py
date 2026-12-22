"""Piloter les deux raquettes avec une commande aléatoire orientée vers la balle."""

from dataclasses import dataclass
from random import Random

import pygame

from .commandes import ORDRE_TOUCHES
from .jeu import Pong


def _touches_supplementaires() -> tuple[str, ...]:
    """Recenser les touches nommées comme au clavier, en éliminant les alias."""
    noms = {pygame.key.name(code) for nom, code in vars(pygame).items()
            if nom.startswith("K_")}
    return tuple(sorted(noms.difference(ORDRE_TOUCHES, {""})))


TOUCHES_SUPPLEMENTAIRES = _touches_supplementaires()


@dataclass(frozen=True)
class Parametres:
    """Réglages propres à Pong, appliqués à chaque nouvelle commande."""

    min_pas_maintien: int = 2
    max_pas_maintien: int = 10
    probabilite_vers_balle: float = 0.5
    oppose_si_pas_vers_balle: float = 0.5
    deux_si_immobile: float = 0.5
    probabilite_touche_supplementaire: float = 0.005
    touches_supplementaires: tuple[str, ...] = TOUCHES_SUPPLEMENTAIRES

    def __post_init__(self):
        """Refuser les intervalles vides et les probabilités hors de [0, 1]."""
        if (type(self.min_pas_maintien) is not int
                or type(self.max_pas_maintien) is not int
                or not 1 <= self.min_pas_maintien <= self.max_pas_maintien):
            raise ValueError("Durées de maintien entières attendues avec 1 ≤ min ≤ max")
        for valeur in (self.probabilite_vers_balle, self.oppose_si_pas_vers_balle,
                       self.deux_si_immobile, self.probabilite_touche_supplementaire):
            if type(valeur) not in (float, int) or not 0 <= valeur <= 1:
                raise ValueError("Probabilité attendue entre 0 et 1")


class Controleur:
    """Tirer une seule commande pour les deux raquettes et les touches sans effet."""

    def __init__(self, graine: int, parametres: Parametres):
        """Démarrer un épisode avec son générateur et sans action en attente."""
        self.generateur = Random(graine)
        self.parametres = parametres
        self.pas_restants = 0
        self.touches = []

    def _directions(self, decalage: int, haut: str, bas: str) -> list[str]:
        """Choisir la direction de référence au hasard si les centres coïncident."""
        p = self.parametres
        en_dessous = decalage > 0 if decalage else self.generateur.choice((True, False))
        vers_balle, oppose = (bas, haut) if en_dessous else (haut, bas)
        if self.generateur.random() < p.probabilite_vers_balle:
            return [vers_balle]
        if self.generateur.random() < p.oppose_si_pas_vers_balle:
            return [oppose]
        return [haut, bas] if self.generateur.random() < p.deux_si_immobile else []

    def choisir_commande(self, jeu: Pong) -> list[str]:
        """Maintenir la commande complète, même si la balle change de direction."""
        if self.pas_restants == 0:
            p = self.parametres
            self.pas_restants = self.generateur.randint(
                p.min_pas_maintien, p.max_pas_maintien
            )
            # Doubler les centres conserve les demi-pixels des dimensions impaires.
            centre_balle = 2 * jeu.balle.y + jeu.regles.taille_balle
            touches = []
            for cote, haut in enumerate(jeu.raquettes):
                decalage = centre_balle - (2 * haut + jeu.regles.hauteur_raquette)
                touches.extend(
                    self._directions(decalage, *ORDRE_TOUCHES[2 * cote:2 * cote + 2])
                )
            touches.extend(
                touche for touche in p.touches_supplementaires
                if self.generateur.random() < p.probabilite_touche_supplementaire
            )
            self.touches = sorted(touches)
        self.pas_restants -= 1
        return self.touches.copy()
