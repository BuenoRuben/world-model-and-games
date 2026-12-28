"""Pendule qui bascule de gauche à droite, remis à zéro par la touche espace."""

from dataclasses import dataclass, fields
from math import cos, pi, radians, sin

import torch
from torch import Tensor

from environments.base import EnvironnementBase

TOUCHE_RESET = "space"


@dataclass(frozen=True)
class Regles:
    """Paramètres de jeux.pendule, longueurs en pixels et durées en pas."""

    largeur: int
    hauteur: int
    fps: int
    echelle: int
    longueur_tige: int
    rayon_boule: int
    amplitude_degres: int
    periode: int
    max_pas_episode: int

    def __post_init__(self):
        """Vérifier que tout le balancement tient dans l'image."""
        for champ in fields(self):
            valeur = getattr(self, champ.name)
            if type(valeur) is not int or valeur < 1:
                raise ValueError(f"{champ.name} doit être un entier positif")
        if self.amplitude_degres >= 90:
            raise ValueError("L'amplitude doit rester inférieure à 90 degrés")
        ecart = self.longueur_tige * sin(radians(self.amplitude_degres))
        if (2 * (ecart + self.rayon_boule) > self.largeur
                or self.longueur_tige + self.rayon_boule > self.hauteur):
            raise ValueError("Image trop petite pour le balancement")


class Pendule(EnvironnementBase):
    """L'angle suit un cosinus : le mouvement se répète sans perdre d'amplitude."""

    canaux = 1
    pixel_min = 0
    pixel_max = 1
    longueur_historique_recommandee = 2

    def __init__(self, regles: Regles, longueur_historique: int = 2):
        """Conserver les règles et partir de la gauche."""
        super().__init__(longueur_historique)
        self.regles = regles
        self.largeur = regles.largeur
        self.hauteur = regles.hauteur
        self.reinitialiser()

    def reinitialiser(self, graine: int = 42) -> Tensor:
        """Repartir de la gauche, sans vitesse. La graine n'a aucun effet."""
        self.phase = 0
        self.pas = 0
        self.termine = False
        return self._historique_initial()

    @property
    def angle(self) -> float:
        """Angle en radians, négatif à gauche de la verticale."""
        amplitude = radians(self.regles.amplitude_degres)
        return -amplitude * cos(2 * pi * self.phase / self.regles.periode)

    def avancer(self, touches: list[str]) -> tuple[Tensor, bool]:
        """Avancer d'une image, ou revenir au départ si espace est pressée."""
        if self.termine:
            raise RuntimeError("Partie terminée, appeler reinitialiser() pour rejouer")
        if TOUCHE_RESET in touches:
            self.phase = 0
        else:
            self.phase = (self.phase + 1) % self.regles.periode
        self.pas += 1
        self.termine = self.pas >= self.regles.max_pas_episode
        return self.rendre(), self.termine

    def rendre(self) -> Tensor:
        """Dessiner la tige et la boule en blanc sur fond noir."""
        y = torch.arange(self.hauteur)[:, None] + 0.5
        x = torch.arange(self.largeur)[None] + 0.5 - self.largeur / 2
        # Coordonnées le long de la tige et perpendiculaires à elle.
        long = x * sin(self.angle) + y * cos(self.angle)
        travers = x * cos(self.angle) - y * sin(self.angle)
        longueur = self.regles.longueur_tige
        tige = (long >= 0) & (long <= longueur) & (travers.abs() <= 0.75)
        boule = (long - longueur) ** 2 + travers ** 2 <= self.regles.rayon_boule ** 2
        return (tige | boule).to(torch.uint8)[None]

    def encoder_entrees(self, touches: list[str]) -> Tensor:
        """Encoder la seule touche utile."""
        return torch.tensor([TOUCHE_RESET in touches], dtype=torch.bool)


def creer_jeu(reglages: dict, graine: int) -> Pendule:
    """Rejouer les règles archivées sans dépendre de la configuration courante."""
    return Pendule(Regles(**reglages), longueur_historique=1)
