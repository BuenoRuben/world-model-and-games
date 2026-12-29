"""Suivre les deux valeurs du latent pendant une simulation au clavier.

À utiliser uniquement avec `dimension_latente = 2`. Les deux valeurs servent
directement de coordonnées, sans projection. Un latent plus grand est refusé :
en afficher deux coordonnées parmi d'autres donnerait une carte trompeuse.

    uv run python -m utils.latent_2d --modele <nom>
"""

import argparse
from importlib import import_module
from pathlib import Path

import pygame
import torch
from torch import Tensor

from models.chargement import charger_world_model
from models.world_model import WorldModel
from utils.affichage import rendre
from utils.clavier import Clavier
from utils.config import CONFIG_DEFAUT, charger_config
from utils.dataset import DatasetEpisodes
from utils.enregistrement import charger
from utils.simulation import Simulation

CARTE = 500
MARGE = 30
BANDEAU = 40


@torch.inference_mode()
def encoder(modele: WorldModel, historiques: Tensor) -> Tensor:
    """Renvoyer un point par fenêtre, celui de la dernière image en séparé."""
    latents = modele.autoencodeur.encoder(historiques)
    return latents[:, -1] if modele.autoencodeur.encodage == "separe" else latents


class Carte:
    """Placer les états observés dans le dataset et relier les voisins."""

    def __init__(self, modele: WorldModel, dataset: DatasetEpisodes, episodes: int):
        """Encoder chaque fenêtre distincte des premiers épisodes."""
        nombre = min(episodes, len(dataset.episodes))
        series = [dataset.historiques_episode(e) for e in range(nombre)]
        fenetres, inverses = torch.unique(
            torch.cat(series), dim=0, return_inverse=True
        )
        self.points = encoder(modele, fenetres)
        self.bas = self.points.min(0).values
        self.etendue = (self.points.max(0).values - self.bas).clamp(min=1e-6)
        centres = self._centres(fenetres[:, -1])
        self.couleurs = [
            (60 + int(195 * x), 90, 60 + int(195 * y))
            for x, y in (centres / torch.tensor(dataset.forme_image[:0:-1])).tolist()
        ]
        # Relier deux états successifs si l'image a bougé d'un pixel au plus.
        self.liens = set()
        for indices in inverses.split([len(serie) for serie in series]):
            paires = torch.stack((indices[:-1], indices[1:]), 1)
            ecarts = (centres[paires[:, 0]] - centres[paires[:, 1]]).norm(dim=1)
            proches = paires[(ecarts > 0) & (ecarts < 1.2)].sort(1).values
            self.liens.update(map(tuple, proches.tolist()))

    @staticmethod
    def _centres(images: Tensor) -> Tensor:
        """Calculer la colonne et la ligne moyennes des pixels allumés."""
        poids = images.sum(1)
        total = poids.sum((1, 2)).clamp(min=1e-6)
        x = (poids.sum(1) * torch.arange(poids.shape[2])).sum(1) / total
        y = (poids.sum(2) * torch.arange(poids.shape[1])).sum(1) / total
        return torch.stack((x, y), 1)

    def position(self, latent: Tensor) -> tuple[int, int]:
        """Convertir un latent en pixels, ramené au bord s'il sort de la carte."""
        relatif = ((latent - self.bas) / self.etendue).clamp(-0.04, 1.04)
        x, y = (MARGE + (CARTE - 2 * MARGE) * relatif).int().tolist()
        return x, y

    def dessiner(self) -> pygame.Surface:
        """Préparer le fond une seule fois."""
        fond = pygame.Surface((CARTE, CARTE))
        fond.fill("#182338")
        places = [self.position(point) for point in self.points]
        for a, b in self.liens:
            pygame.draw.line(fond, "#41516B", places[a], places[b])
        for place, couleur in zip(places, self.couleurs, strict=True):
            pygame.draw.circle(fond, couleur, place, 4)
        return fond


def visualiser(jeu: str, nom: str, *, episodes: int = 100,
               racine: Path = CONFIG_DEFAUT.parent, pas_latents: int = 0) -> None:
    """Afficher la simulation à gauche et le latent qu'elle utilise à droite."""
    modele, meta = charger_world_model(jeu, nom, racine=racine / "results")
    dimension = modele.dynamique.dimension_latente
    if dimension != 2:
        raise ValueError(
            f"Visualisation réservée aux latents de 2 dimensions, ici {dimension}"
        )
    dataset = DatasetEpisodes(
        racine / "data" / jeu / "datasets" / meta["dataset"], "entrainement"
    )
    match = charger(dataset.collecte / dataset.episodes[0]["fichier"],
                    inclure_images=False)
    depart = import_module(f"environments.{jeu}.jeu").creer_jeu(
        match.reglages, match.graine
    ).rendre()
    simulation = Simulation(
        modele, meta["vocabulaire"], meta["pixel_min"], meta["pixel_max"], pas_latents
    )
    etendue = simulation.pixel_max - simulation.pixel_min
    _, hauteur, largeur = depart.shape
    echelle = max(1, CARTE // max(hauteur, largeur))
    cadre = pygame.Rect(0, 0, largeur * echelle, hauteur * echelle)

    pygame.display.init()
    pygame.font.init()
    try:
        ecran = pygame.display.set_mode((cadre.width + CARTE, CARTE + BANDEAU))
        pygame.display.set_caption(f"Latent 2D de {nom}")
        carte = Carte(modele, dataset, episodes)
        fond = carte.dessiner()
        police = pygame.font.SysFont("segoeui", 16)
        horloge, clavier, trace = pygame.time.Clock(), Clavier(), []
        image = simulation.reinitialiser(depart)[-1]
        while True:
            # Le vrai latent du prochain pas, même s'il sort de la carte. En séparé,
            # celui de la dernière image.
            latent = simulation.latent.reshape(-1, dimension)[-1]
            place = carte.position(latent)
            trace = (trace + [place])[-15:]
            droite = fond.copy()
            if len(trace) > 1:
                pygame.draw.lines(droite, "white", False, trace, 2)
            pygame.draw.circle(droite, "white", place, 9, 3)
            ecran.fill("#182338")
            ecran.blit(droite, (cadre.width, 0))
            texte = f"z = ({latent[0]:.1f}, {latent[1]:.1f})   Échap : quitter"
            ecran.blit(police.render(texte, True, "white"),
                       (cadre.width + MARGE, CARTE + 8))
            pixels = (image.numpy() - float(simulation.pixel_min)) / etendue
            rendre(ecran.subsurface(cadre), pixels)
            horloge.tick(match.reglages.get("fps", 10))
            evenements = pygame.event.get()
            if any(e.type == pygame.QUIT or (e.type == pygame.KEYDOWN
                                             and e.key == pygame.K_ESCAPE)
                   for e in evenements):
                return
            image = simulation.step([touche for touche in clavier.lire(evenements)
                                     if touche in simulation.vocabulaire])
    finally:
        pygame.font.quit()
        pygame.display.quit()


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(
        description="Visualiser un latent, uniquement s'il a 2 dimensions."
    )
    analyseur.add_argument("--modele", required=True,
                           help="World model dont dimension_latente vaut 2")
    analyseur.add_argument("--jeu", help="Par défaut, celui de pipeline.toml")
    analyseur.add_argument("--pas-latents", type=int,
                           help="Remplacer simulation.pas_latents, -1 pour ne jamais "
                                "repasser par une image")
    arguments = analyseur.parse_args()
    config = charger_config()
    pas_latents = arguments.pas_latents
    if pas_latents is None:
        pas_latents = config.get("simulation", {}).get("pas_latents", 0)
    try:
        visualiser(arguments.jeu or config["experience"]["jeu"], arguments.modele,
                   pas_latents=pas_latents)
    except ValueError as erreur:
        analyseur.error(str(erreur))
