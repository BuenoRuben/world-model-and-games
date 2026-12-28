"""Carré déplacé librement dans une petite image avec les flèches."""

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from environments.base import EnvironnementBase

FLECHES = ("left", "right", "up", "down")


@dataclass(frozen=True)
class Regles:
    """Paramètres de jeux.carre, exprimés en pixels de l'image du modèle."""

    largeur: int
    hauteur: int
    cote: int
    fps: int
    echelle: int
    max_pas_episode: int

    def __post_init__(self):
        """Vérifier que le carré peut se déplacer dans l'image."""
        for champ in fields(self):
            valeur = getattr(self, champ.name)
            if type(valeur) is not int or valeur < 1:
                raise ValueError(f"{champ.name} doit être un entier positif")
        if self.cote >= min(self.largeur, self.hauteur):
            raise ValueError("Le carré doit être plus petit que l'image")


class Carre(EnvironnementBase):
    """L'image montre tout l'état : la colonne et la ligne du carré."""

    canaux = 1
    pixel_min = 0
    pixel_max = 1
    longueur_historique_recommandee = 1

    def __init__(self, regles: Regles, longueur_historique: int = 1):
        """Conserver les règles et placer le carré au centre."""
        super().__init__(longueur_historique)
        self.regles = regles
        self.largeur = regles.largeur
        self.hauteur = regles.hauteur
        self.reinitialiser()

    def reinitialiser(self, graine: int = 42) -> Tensor:
        """Replacer le carré au centre. La graine n'a aucun effet."""
        self.x = (self.largeur - self.regles.cote) // 2
        self.y = (self.hauteur - self.regles.cote) // 2
        self.pas = 0
        self.termine = False
        return self._historique_initial()

    def avancer(self, touches: list[str]) -> tuple[Tensor, bool]:
        """Déplacer d'un pixel par axe. Deux flèches opposées s'annulent."""
        if self.termine:
            raise RuntimeError("Partie terminée, appeler reinitialiser() pour rejouer")
        gauche, droite, haut, bas = (fleche in touches for fleche in FLECHES)
        cote = self.regles.cote
        self.x = max(0, min(self.largeur - cote, self.x + droite - gauche))
        self.y = max(0, min(self.hauteur - cote, self.y + bas - haut))
        self.pas += 1
        self.termine = self.pas >= self.regles.max_pas_episode
        return self.rendre(), self.termine

    def rendre(self) -> Tensor:
        """Dessiner le carré en blanc sur fond noir."""
        image = torch.zeros((1, self.hauteur, self.largeur), dtype=torch.uint8)
        cote = self.regles.cote
        image[0, self.y:self.y + cote, self.x:self.x + cote] = 1
        return image

    def encoder_entrees(self, touches: list[str]) -> Tensor:
        """Encoder gauche, droite, haut, bas dans cet ordre."""
        return torch.tensor([fleche in touches for fleche in FLECHES], dtype=torch.bool)


def creer_jeu(reglages: dict, graine: int) -> Carre:
    """Rejouer les règles archivées sans dépendre de la configuration courante."""
    return Carre(Regles(**reglages))
