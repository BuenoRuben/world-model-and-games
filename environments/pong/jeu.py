"""Match de raquettes sans dépendance à la fenêtre."""

from torch import Tensor

from environments.base import EnvironnementBase

from .commandes import encoder_touches, deplacer_raquettes
from .physique import Balle
from .rendu import rendre_image
from .regles import Regles


class Pong(EnvironnementBase):
    """Un épisode s'étend du premier service à la victoire ou à la limite de pas."""

    canaux = 1
    pixel_min = 0
    pixel_max = 1
    longueur_historique_recommandee = 2

    def __init__(self, config: dict):
        """Charger les paramètres du jeu et la longueur choisie par le modèle."""
        historique = config.get("dataset", {}).get("longueur_historique")
        if historique is None:
            historique = config["dynamique"]["longueur_historique"]
        super().__init__(historique)
        self.regles = Regles(**config["jeux"]["pong"])
        self.largeur = self.regles.largeur
        self.hauteur = self.regles.hauteur
        self.reinitialiser(config["experience"]["graine"])

    def _servir(self, receveur: int) -> None:
        """Placer la balle au centre du terrain en direction du receveur."""
        taille = self.regles.taille_balle
        self.balle = Balle(
            x=(self.largeur - taille) // 2,
            y=(self.hauteur + self.regles.hauteur_score - taille) // 2,
            dx=-1 if receveur == 0 else 1,
            dy=-1,
        )

    def reinitialiser(self, graine: int = 42) -> Tensor:
        """Réinitialiser le match, avec un premier service toujours vers la gauche.

        L'image initiale ne montre pas la direction de la balle. Un côté fixe
        permet de la prévoir. La graine n'a donc plus d'effet sur Pong.
        """
        self.scores = [0, 0]
        self.termine = False
        self.pas = 0
        centre = (self.hauteur + self.regles.hauteur_score) // 2
        self.raquettes = [centre - self.regles.hauteur_raquette // 2] * 2
        self._servir(0)
        return self._historique_initial()

    def avancer(self, touches: list[str]) -> tuple[Tensor, bool]:
        """Jouer une image, avec remise en jeu immédiate après un point non final."""
        if self.termine:
            raise RuntimeError("Match terminé, appeler reinitialiser() pour rejouer")
        deplacer_raquettes(
            self.raquettes, touches, self.regles.hauteur_score,
            self.hauteur - self.regles.hauteur_raquette,
        )
        marqueur = self.balle.avancer(self.regles, self.raquettes)
        self.pas += 1
        self.termine = self.pas >= self.regles.max_pas_episode
        if marqueur is not None:
            self.scores[marqueur] += 1
            self.termine = (self.termine
                            or self.scores[marqueur] >= self.regles.points_victoire)
            if not self.termine:
                self._servir(marqueur)
        return self.rendre(), self.termine

    def rendre(self) -> Tensor:
        """Produire l'image complète, score inclus."""
        return rendre_image(
            self.regles, self.raquettes, (self.balle.x, self.balle.y), self.scores
        )

    def encoder_entrees(self, touches: list[str]) -> Tensor:
        """Encoder Z, S, haut, bas dans cet ordre."""
        return encoder_touches(touches)


def creer_jeu(reglages: dict, graine: int) -> Pong:
    """Rejouer les règles archivées sans dépendre de la configuration courante."""
    return Pong({
        "jeux": {"pong": reglages},
        "experience": {"graine": graine},
        "dataset": {"longueur_historique": 1},
    })
