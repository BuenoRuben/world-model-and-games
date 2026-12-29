"""Simuler une partie dans les prédictions du modèle, sans le jeu d'origine."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from models.chargement import charger_world_model
from models.world_model import WorldModel
from utils.config import CONFIG_DEFAUT
from utils.dataset import DatasetEpisodes, encoder_commandes


def arrondir_pixels(sortie: Tensor, pixel_min: int, pixel_max: int) -> Tensor:
    """Ramener une sortie du modèle aux niveaux de pixels du jeu, en uint8."""
    # Arrondir au niveau de pixel le plus proche, 0,5 devenant 1 en binaire.
    # torch.round arrondirait 0,5 à 0.
    pixels = (sortie.clamp(0, 1) * (pixel_max - pixel_min) + 0.5).floor() + pixel_min
    return pixels.to(torch.uint8)


class Simulation:
    """S'utiliser comme un jeu, chaque image prédite servant à prédire la suivante.

    La simulation ne prédit pas la fin du match. L'appelant décide quand
    arrêter d'appeler `step`.
    """

    def __init__(self, modele: WorldModel, vocabulaire: list[str],
                 pixel_min: int = 0, pixel_max: int = 1):
        """Recevoir les touches dans l'ordre appris et la plage de pixels du jeu."""
        if len(vocabulaire) != modele.dynamique.nombre_commandes:
            raise ValueError("Le vocabulaire ne correspond pas à la dynamique")
        self.modele = modele.eval()
        self.vocabulaire = vocabulaire
        self.pixel_min = pixel_min
        self.pixel_max = pixel_max
        self.historique = None

    @classmethod
    def charger(cls, jeu: str, nom: str, device: str | torch.device = "cpu", *,
                racine: Path = CONFIG_DEFAUT.parent / "results") -> "Simulation":
        """Recharger un world model avec les touches et les pixels de sa dynamique."""
        modele, meta = charger_world_model(jeu, nom, device, racine=racine)
        return cls(modele, meta["vocabulaire"], meta["pixel_min"], meta["pixel_max"])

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
        self.historique = image.cpu().repeat(longueur, 1, 1, 1)
        return self.historique.clone()

    @torch.inference_mode()
    def step(self, touches: list[str]) -> Tensor:
        """Prédire l'image suivante en uint8 et la réinjecter dans l'historique."""
        if self.historique is None:
            raise RuntimeError("Appeler reinitialiser() avant step()")
        inconnues = sorted(set(touches) - set(self.vocabulaire))
        if inconnues:
            raise ValueError(f"Touches inconnues du modèle : {inconnues}")
        device = next(self.modele.parameters()).device
        etendue = self.pixel_max - self.pixel_min
        historique = (self.historique.to(device).float() - self.pixel_min) / etendue
        commande = torch.from_numpy(encoder_commandes([touches], self.vocabulaire))
        sortie = self.modele(historique[None], commande.float().to(device))[0]
        image = arrondir_pixels(sortie, self.pixel_min, self.pixel_max).cpu()
        self.historique = torch.cat((self.historique[1:], image[None]))
        return image.clone()


def simuler_episode(
    jeu: str, modele: str, device: str | torch.device = "cpu", *,
    split: str = "test", episode: int = 0,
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
        reseaux, meta["vocabulaire"], meta["pixel_min"], meta["pixel_max"]
    )
    dataset = DatasetEpisodes(donnees / jeu / "datasets" / meta["dataset"], split)
    if not 0 <= episode < len(dataset.episodes):
        raise ValueError(f"{split} contient {len(dataset.episodes)} épisodes, "
                         f"numérotés à partir de 0 : {episode} demandé")
    reelles, commandes = dataset.lire_episode(episode)
    simulees = [simulation.reinitialiser(torch.from_numpy(reelles[0]))[-1]]
    simulees += [simulation.step(touches) for touches in commandes]
    return reelles, torch.stack(simulees).numpy()
