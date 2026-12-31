"""Simuler une partie dans les prédictions du modèle, sans le jeu d'origine."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from models.chargement import charger_world_model
from models.world_model import WorldModel
from utils.config import CONFIG_DEFAUT, verifier_pas_latents
from utils.dataset import DatasetEpisodes, encoder_commandes


def arrondir_pixels(sortie: Tensor, pixel_min: int, pixel_max: int) -> Tensor:
    """Ramener une sortie du modèle aux niveaux de pixels du jeu, en uint8."""
    # Arrondir au niveau de pixel le plus proche, 0,5 devenant 1 en binaire.
    # torch.round arrondirait 0,5 à 0.
    pixels = (sortie.clamp(0, 1) * (pixel_max - pixel_min) + 0.5).floor() + pixel_min
    return pixels.to(torch.uint8)


class Deroulement:
    """Enchaîner les prédictions de plusieurs parties, toujours dans le même ordre.

    `pas_latents` fixe combien de pas partent du latent prédit avant de repasser
    par les images prédites, arrondies puis réencodées. 0 : à chaque pas.
    -1 : jamais après le départ.

    En encodage conjoint, le décodeur redonne toute la fenêtre. Par défaut, on ne
    garde que sa dernière image, à la suite des images déjà prédites. Avec
    `fenetre_decodee`, on réencode la fenêtre redonnée par le dernier latent.

    `memoire` est celle de la dynamique, None au départ ou si elle n'en a pas. Elle
    est gardée du début à la fin, même quand on repasse par une image.
    """

    def __init__(self, modele: WorldModel, historique: Tensor, pixel_min: int,
                 pixel_max: int, pas_latents: int = 0, fenetre_decodee: bool = False):
        """Partir d'historiques uint8 (parties, images, canaux, hauteur, largeur)."""
        self.modele = modele
        self.historique = historique
        self.pixel_min = pixel_min
        self.pixel_max = pixel_max
        self.pas_latents = verifier_pas_latents(pas_latents)
        self.fenetre_decodee = fenetre_decodee
        # Dernières images avant l'arrondi, entre 0 et 1.
        self.sortie = self._normaliser(historique[:, -1])
        self.memoire = None
        self._latents = None
        self._enchaines = 0

    def _normaliser(self, images: Tensor) -> Tensor:
        """Ramener les pixels du jeu entre 0 et 1."""
        return (images.float() - self.pixel_min) / (self.pixel_max - self.pixel_min)

    @property
    def latents(self) -> Tensor:
        """Donner les latents d'où partira le prochain pas."""
        if self._latents is None:
            self._latents = self.modele.autoencodeur.encoder(
                self._normaliser(self.historique)
            )
        return self._latents

    def garder(self, nombre: int) -> None:
        """Abandonner les parties terminées, placées après les autres."""
        self.historique = self.historique[:nombre]
        if self._latents is not None:
            self._latents = self._latents[:nombre]
        if self.memoire is not None:
            self.memoire = self.memoire[:nombre]

    def placer(self, latents: Tensor) -> None:
        """Repartir de latents choisis et reprendre toutes les images redonnées.

        La mémoire est effacée : le prochain pas relit tout l'historique.
        """
        sortie = self.modele.autoencodeur.decoder(latents)
        self.sortie = sortie[:, -1]
        self.historique = arrondir_pixels(sortie, self.pixel_min, self.pixel_max)
        self._latents, self._enchaines, self.memoire = latents, 0, None

    def avancer(self, commandes: Tensor) -> Tensor:
        """Prédire l'image suivante de chaque partie, arrondie aux pixels du jeu."""
        latents, sortie, self.memoire = self.modele.predire(
            self.latents, commandes, self.memoire
        )
        self.sortie = sortie[:, -1]
        images = arrondir_pixels(sortie, self.pixel_min, self.pixel_max)
        if self.fenetre_decodee and images.shape == self.historique.shape:
            self.historique = images
        else:
            self.historique = torch.cat((self.historique[:, 1:], images[:, -1:]), dim=1)
        if self._enchaines == self.pas_latents:
            self._latents, self._enchaines = None, 0
        else:
            self._latents, self._enchaines = latents, self._enchaines + 1
        return images[:, -1]


class Simulation:
    """S'utiliser comme un jeu, chaque prédiction servant à la suivante.

    `pas_latents` et `fenetre_decodee` choisissent quand et avec quelles images
    repasser par l'encodeur, voir `Deroulement`. La simulation ne prédit pas la fin
    du match. L'appelant décide quand arrêter d'appeler `step`.
    """

    def __init__(self, modele: WorldModel, vocabulaire: list[str],
                 pixel_min: int = 0, pixel_max: int = 1, pas_latents: int = 0,
                 fenetre_decodee: bool = False):
        """Recevoir les touches dans l'ordre appris et la plage de pixels du jeu."""
        if len(vocabulaire) != modele.dynamique.nombre_commandes:
            raise ValueError("Le vocabulaire ne correspond pas à la dynamique")
        self.modele = modele.eval()
        self.vocabulaire = vocabulaire
        self.pixel_min = pixel_min
        self.pixel_max = pixel_max
        self.pas_latents = verifier_pas_latents(pas_latents)
        self.fenetre_decodee = fenetre_decodee
        self._deroulement = None

    @classmethod
    def charger(cls, jeu: str, nom: str, device: str | torch.device = "cpu", *,
                racine: Path = CONFIG_DEFAUT.parent / "results",
                pas_latents: int = 0, fenetre_decodee: bool = False) -> "Simulation":
        """Recharger un world model avec les touches et les pixels de sa dynamique."""
        modele, meta = charger_world_model(jeu, nom, device, racine=racine)
        return cls(modele, meta["vocabulaire"], meta["pixel_min"], meta["pixel_max"],
                   pas_latents, fenetre_decodee)

    @property
    def historique(self) -> Tensor | None:
        """Donner les dernières images prédites, ou None avant le départ."""
        return None if self._deroulement is None else (
            self._deroulement.historique[0].cpu()
        )

    @property
    def latent(self) -> Tensor:
        """Donner le latent d'où partira le prochain pas, un par image en séparé."""
        return self._deroulement.latents[0]

    @property
    def memoire(self) -> Tensor | None:
        """Donner la mémoire de la dernière couche, None avant le premier pas."""
        memoire = self._deroulement.memoire
        return None if memoire is None else memoire[0, -1]

    @property
    def sortie(self) -> Tensor:
        """Donner la dernière image avant l'arrondi, entre 0 et 1."""
        return self._deroulement.sortie[0].cpu()

    @torch.inference_mode()
    def placer(self, point: Tensor) -> Tensor:
        """Choisir le latent d'où partira le prochain pas et décoder son image.

        En encodage séparé, toutes les images de l'historique prennent ce latent,
        comme au départ d'une partie.
        """
        if self._deroulement is None:
            raise RuntimeError("Appeler reinitialiser() avant placer()")
        latents = self._deroulement.latents
        self._deroulement.placer(point.to(latents).expand_as(latents).clone())
        return self.historique[-1]

    def reinitialiser(self, image: Tensor) -> Tensor:
        """Démarrer avec H copies d'une image uint8 (canaux, hauteur, largeur).

        Aucun mouvement n'est visible dans cette amorce : la direction de la
        balle doit pouvoir se déduire de l'image seule.
        """
        if image.dtype != torch.uint8:
            raise ValueError("L'image de départ doit être en uint8")
        if tuple(image.shape) != tuple(self.modele.autoencodeur.forme_image):
            raise ValueError("Dimensions de l'image de départ incompatibles")
        longueur = self.modele.dynamique.longueur_historique
        device = next(self.modele.parameters()).device
        historique = image.to(device).repeat(1, longueur, 1, 1, 1)
        self._deroulement = Deroulement(
            self.modele, historique, self.pixel_min, self.pixel_max, self.pas_latents,
            self.fenetre_decodee,
        )
        return self.historique.clone()

    @torch.inference_mode()
    def step(self, touches: list[str]) -> Tensor:
        """Prédire l'image suivante en uint8 et la réinjecter dans l'historique."""
        if self._deroulement is None:
            raise RuntimeError("Appeler reinitialiser() avant step()")
        inconnues = sorted(set(touches) - set(self.vocabulaire))
        if inconnues:
            raise ValueError(f"Touches inconnues du modèle : {inconnues}")
        device = next(self.modele.parameters()).device
        commande = torch.from_numpy(encoder_commandes([touches], self.vocabulaire))
        return self._deroulement.avancer(commande.float().to(device))[0].cpu()


def simuler_episode(
    jeu: str, modele: str, device: str | torch.device = "cpu", *,
    split: str = "test", episode: int = 0, pas_latents: int = 0,
    fenetre_decodee: bool = False,
    donnees: Path = CONFIG_DEFAUT.parent / "data",
    racine: Path = CONFIG_DEFAUT.parent / "results",
) -> tuple[np.ndarray, np.ndarray]:
    """Rejouer les touches d'un match et renvoyer les images réelles et simulées.

    Le match vient du dataset d'entraînement de la dynamique. Les deux
    tableaux uint8 (T + 1, canaux, hauteur, largeur) partagent l'image de
    départ, seule image réelle fournie au modèle.
    """
    reseaux, meta = charger_world_model(jeu, modele, device, racine=racine)
    simulation = Simulation(
        reseaux, meta["vocabulaire"], meta["pixel_min"], meta["pixel_max"],
        pas_latents, fenetre_decodee,
    )
    dataset = DatasetEpisodes(donnees / jeu / "datasets" / meta["dataset"], split)
    if not 0 <= episode < len(dataset.episodes):
        raise ValueError(f"{split} contient {len(dataset.episodes)} épisodes, "
                         f"numérotés à partir de 0 : {episode} demandé")
    reelles, commandes = dataset.lire_episode(episode)
    simulees = [simulation.reinitialiser(torch.from_numpy(reelles[0]))[-1]]
    simulees += [simulation.step(touches) for touches in commandes]
    return reelles, torch.stack(simulees).numpy()
