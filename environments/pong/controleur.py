"""Piloter les deux raquettes, au hasard vers la balle ou sans jamais la manquer."""

from dataclasses import dataclass, replace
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
    fraction_parties_parfaites: float = 0.0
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
        for valeur in (self.fraction_parties_parfaites, self.probabilite_vers_balle,
                       self.oppose_si_pas_vers_balle, self.deux_si_immobile,
                       self.probabilite_touche_supplementaire):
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
        fraction = parametres.fraction_parties_parfaites
        # Sans partie parfaite, garder les tirages des collectes antérieures.
        self.parfait = fraction > 0 and self.generateur.random() < fraction
        self.receveur = None
        self.impact = 0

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

    def _directions_parfaites(self, jeu: Pong) -> list[str]:
        """Placer la raquette qui reçoit là où la balle arrivera.

        Le point d'impact est tiré à chaque frappe pour varier les retours.
        L'autre raquette attend.
        """
        regles, balle = jeu.regles, replace(jeu.balle)
        receveur = 0 if balle.dx < 0 else 1
        if receveur != self.receveur:
            self.receveur = receveur
            # Écart entre les hauts de la raquette et de la balle, contact compris.
            self.impact = self.generateur.randint(
                1 - regles.hauteur_raquette, regles.taille_balle - 1
            )
        gauche, droite = regles.x_raquettes
        contact = (gauche + regles.largeur_raquette if receveur == 0
                   else droite - regles.taille_balle)
        # La balle avance encore verticalement pendant le pas du contact.
        for _ in range(abs(balle.x - contact) + 1):
            balle.avancer(regles, jeu.raquettes)
        cible = max(regles.hauteur_score, min(
            regles.hauteur - regles.hauteur_raquette, balle.y + self.impact
        ))
        haut, bas = ORDRE_TOUCHES[2 * receveur:2 * receveur + 2]
        ecart = cible - jeu.raquettes[receveur]
        return [bas] if ecart > 0 else [haut] if ecart < 0 else []

    def choisir_commande(self, jeu: Pong) -> list[str]:
        """Maintenir la commande, sauf les directions d'une partie parfaite."""
        if self.pas_restants == 0:
            p = self.parametres
            self.pas_restants = self.generateur.randint(
                p.min_pas_maintien, p.max_pas_maintien
            )
            # Doubler les centres conserve les demi-pixels des dimensions impaires.
            centre_balle = 2 * jeu.balle.y + jeu.regles.taille_balle
            touches = []
            for cote, haut in enumerate(() if self.parfait else jeu.raquettes):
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
        if self.parfait:
            return sorted(self.touches + self._directions_parfaites(jeu))
        return self.touches.copy()
