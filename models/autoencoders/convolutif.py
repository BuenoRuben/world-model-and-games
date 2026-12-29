"""Autoencodeur à convolutions configurable par couche."""

from math import isfinite, prod

from torch import Tensor, nn

from ..activations import couches_dropout, creer_activation, lire_dropout
from .base import Auto_Encoder


def _bloc(
    nom: str, config: dict, forme: tuple, sortie: int
) -> tuple[nn.Sequential, tuple]:
    """Construire un bloc et déduire sa forme sans faire circuler de fausse image."""
    inverse = nom == "decodeur"
    convolution = nn.ConvTranspose2d if inverse else nn.Conv2d
    cles = ("canaux", "kernel_size", "stride", "padding", "activation")
    listes = [config.get(cle) for cle in cles]
    if not all(isinstance(liste, list) for liste in listes):
        raise ValueError(f"{nom} attend les listes {', '.join(cles)}")
    nombre = len(listes[0])
    if any(len(liste) != nombre for liste in listes):
        raise ValueError(f"{nom} attend des listes de même longueur")
    dropout = lire_dropout(config, nombre, f"autoencodeur.{nom}")
    if inverse and nombre and dropout[-1]:
        raise ValueError("La dernière valeur de autoencodeur.decodeur.dropout doit "
                         "être 0 : cette couche produit l'image")

    couches = []
    entree, hauteur, largeur = forme
    for i, (canaux, k, stride, padding, activation) in enumerate(zip(*listes), 1):
        contexte = f"{nom}, couche {i}"
        derniere = inverse and i == nombre
        if derniere and canaux == "auto":
            canaux = sortie
        if any(type(n) is not int or n < 1 for n in (canaux, k, stride)):
            raise ValueError(f"{contexte} : canaux, kernel_size ou stride invalide")
        if type(padding) is not int or padding < 0:
            raise ValueError(f"{contexte} : padding entier positif ou nul requis")

        if inverse:
            hauteur = (hauteur - 1) * stride - 2 * padding + k
            largeur = (largeur - 1) * stride - 2 * padding + k
        else:
            hauteur = (hauteur + 2 * padding - k) // stride + 1
            largeur = (largeur + 2 * padding - k) // stride + 1
        if min(hauteur, largeur) < 1:
            raise ValueError(f"{contexte} : dimensions spatiales impossibles")
        couches.append(convolution(entree, canaux, k, stride, padding))
        couches.append(creer_activation(activation, contexte))
        # Des pixels voisins se ressemblent : couper des canaux entiers.
        couches.extend(couches_dropout(dropout[i - 1], nn.Dropout2d))
        entree = canaux
    return nn.Sequential(*couches), (entree, hauteur, largeur)


class AutoencodeurConvolutif(Auto_Encoder):
    """Encoder chaque image ou l’historique complet avec un seul réseau."""

    def __init__(
        self, forme_image: tuple[int, int, int], config: dict,
        longueur_historique: int | None = None,
    ):
        """Déduire les canaux du réseau à partir des dimensions du dataset."""
        super().__init__(forme_image, config.get("dimension_latente"))
        mode = config.get("encodage", "conjoint")
        if config.get("architecture") != "conv" or mode not in ("separe", "conjoint"):
            raise ValueError("Architecture conv et encodage separe ou conjoint requis")

        self.forme_reseau = self.forme_image
        if mode == "conjoint":
            if type(longueur_historique) is not int or longueur_historique < 1:
                raise ValueError("longueur_historique doit être un entier positif")
            c, h, w = self.forme_image
            self.forme_entree = (longueur_historique, c, h, w)
            self.forme_reseau = (longueur_historique * c, h, w)

        canaux = self.forme_reseau[0]
        encodeur, cartes = _bloc(
            "encodeur", config.get("encodeur", {}), self.forme_reseau, canaux,
        )
        decodeur, sortie = _bloc(
            "decodeur", config.get("decodeur", {}), cartes, canaux
        )
        if sortie != self.forme_reseau:
            raise ValueError(f"Sortie du décodeur {sortie} ≠ {self.forme_reseau}")

        projection = config["encodeur"].get("activation_linear", "identity")
        expansion = config["decodeur"].get("activation_linear", "identity")
        self.encodeur = nn.Sequential(
            encodeur, nn.Flatten(), nn.Linear(prod(cartes), self.dimension_latente),
            creer_activation(projection, "encodeur.activation_linear"),
        )
        self.decodeur = nn.Sequential(
            nn.Linear(self.dimension_latente, prod(cartes)),
            creer_activation(expansion, "decodeur.activation_linear"),
            nn.Unflatten(1, cartes), decodeur,
        )
        self._initialiser_sortie(config["decodeur"].get("biais_sortie"))

    def _initialiser_sortie(self, biais: float | None) -> None:
        """Choisir la clarté des premières images, sans toucher aux autres poids.

        Sur des images presque noires, le décodeur commence sinon par assombrir
        tous les pixels. Cette poussée commune à tous les exemples peut coller
        les latents à une borne de tanh, où le gradient disparaît.
        """
        if biais is None:
            return
        if type(biais) not in (int, float) or not isfinite(biais):
            raise ValueError("autoencodeur.decodeur.biais_sortie doit être un nombre")
        couches = (nn.Linear, nn.ConvTranspose2d)
        derniere = [c for c in self.decodeur.modules() if isinstance(c, couches)][-1]
        nn.init.constant_(derniere.bias, biais)

    def encoder(self, images: Tensor) -> Tensor:
        """Fusionner temps et canaux en conjoint, garder le temps en séparé."""
        rang = len(self.forme_entree)
        if images.shape[-rang:] != self.forme_entree:
            raise ValueError(f"Forme d’image attendue {self.forme_entree}")
        latents = self.encodeur(images.reshape(-1, *self.forme_reseau))
        return latents.reshape(*images.shape[:-rang], self.dimension_latente)

    def decoder(self, latents: Tensor) -> Tensor:
        """Reconstituer C, H, W pour chaque image de chaque historique."""
        if latents.shape[-1:] != (self.dimension_latente,):
            raise ValueError(f"Dimension latente attendue {self.dimension_latente}")
        images = self.decodeur(latents.reshape(-1, self.dimension_latente))
        return images.reshape(*latents.shape[:-1], *self.forme_entree)
