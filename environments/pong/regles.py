"""Dimensions et réglages du match."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Regles:
    """Paramètres de jeux.pong, exprimés en pixels de l'image du modèle."""

    largeur: int
    hauteur: int
    fps: int
    echelle: int
    points_victoire: int
    max_pas_episode: int
    hauteur_score: int
    taille_balle: int
    largeur_raquette: int
    hauteur_raquette: int
    marge_raquette: int

    def __post_init__(self):
        """Vérifier que le terrain et les scores tiennent dans l'image."""
        for champ in fields(self):
            valeur = getattr(self, champ.name)
            if type(valeur) is not int or valeur < 1:
                raise ValueError(f"{champ.name} doit être un entier positif")
        if self.hauteur_score < 3 or 4 * self.points_victoire > self.largeur:
            raise ValueError("Espace insuffisant pour les barres du score")
        if (self.hauteur - self.hauteur_score
                <= self.hauteur_raquette + self.taille_balle):
            raise ValueError("Terrain trop bas pour les raquettes et la balle")
        espace_lateral = self.marge_raquette + self.largeur_raquette + 1
        if self.largeur < 2 * espace_lateral + self.taille_balle:
            raise ValueError("Terrain trop étroit pour le service")

    @property
    def x_raquettes(self) -> tuple[int, int]:
        """Renvoyer le bord gauche de chaque raquette."""
        return (self.marge_raquette,
                self.largeur - self.marge_raquette - self.largeur_raquette)
