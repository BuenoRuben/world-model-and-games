"""Suivre les deux valeurs du latent pendant une simulation au clavier.

À utiliser uniquement avec `dimension_latente = 2`. Les deux valeurs servent
directement de coordonnées, sans projection. Un latent plus grand est refusé :
en afficher deux coordonnées parmi d'autres donnerait une carte trompeuse.

    uv run python -m utils.latent_2d --modele <nom>
"""

import argparse
from importlib import import_module
from math import dist
from pathlib import Path

import pygame
import torch
from torch import Tensor

from models.chargement import charger_world_model
from models.dynamiques import exiger_mlp
from models.world_model import WorldModel
from utils.affichage import rendre
from utils.clavier import Clavier
from utils.config import (
    CONFIG_DEFAUT, ajouter_options_simulation, charger_config, choisir_simulation,
)
from utils.dataset import DatasetEpisodes
from utils.enregistrement import charger
from utils.simulation import Simulation

CARTE = 500
MARGE = 30
BANDEAU = 40
# Distance en pixels à laquelle un clic attrape encore le point.
_DISTANCE_SAISIE = 15
_LARGEUR_BOUTON = 140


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
        self.fenetres = fenetres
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

    def latent(self, place: tuple[int, int]) -> Tensor:
        """Retrouver le latent d'un pixel, sans sortir de la carte."""
        relatif = (torch.tensor(place) - MARGE) / (CARTE - 2 * MARGE)
        return self.bas + self.etendue * relatif.clamp(-0.04, 1.04)

    @torch.inference_mode()
    def part_reconstruite(self, modele: WorldModel) -> float:
        """Compter les états connus dont la dernière image est bien redonnée."""
        images = modele.autoencodeur(self.fenetres)[:, -1]
        justes = (images - self.fenetres[:, -1]).abs() < 0.5
        return justes.flatten(1).all(1).float().mean().item()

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


class Controles:
    """Suivre la pause, les niveaux de gris et le point tenu à la souris."""

    def __init__(self, zone: pygame.Rect, *, interact: bool, gris: bool):
        """Placer les deux boutons côte à côte dans la zone donnée."""
        largeur = min(_LARGEUR_BOUTON, zone.width // 2 - 5)
        self.bouton_pause = pygame.Rect(zone.x, zone.y, largeur, zone.height)
        self.bouton_gris = self.bouton_pause.move(largeur + 10, 0)
        self.interact = interact
        self.gris = gris
        self.pause = False
        self.saisi = False

    @property
    def jeu_en_cours(self) -> bool:
        """Dire si la simulation doit avancer."""
        return not self.pause and not self.saisi

    def lire(self, evenements: list[pygame.event.Event],
             point: tuple[int, int]) -> tuple[int, int] | None:
        """Renvoyer la dernière position où le point a été tiré, ou None."""
        cible = None
        for evenement in evenements:
            if evenement.type == pygame.MOUSEBUTTONDOWN and evenement.button == 1:
                if self.bouton_pause.collidepoint(evenement.pos):
                    self.pause = not self.pause
                elif self.bouton_gris.collidepoint(evenement.pos):
                    self.gris = not self.gris
                elif self.interact and dist(evenement.pos, point) <= _DISTANCE_SAISIE:
                    self.saisi = True
            elif evenement.type == pygame.MOUSEMOTION and self.saisi:
                cible = evenement.pos
            elif evenement.type == pygame.MOUSEBUTTONUP and evenement.button == 1:
                self.saisi = False
        return cible

    def dessiner(self, ecran: pygame.Surface, police: pygame.font.Font) -> None:
        """Écrire sur chaque bouton ce que fera un clic."""
        for zone, texte in (
            (self.bouton_pause, "Reprendre" if self.pause else "Pause"),
            (self.bouton_gris, "Noir et blanc" if self.gris else "Niveaux de gris"),
        ):
            pygame.draw.rect(ecran, "#41516B", zone, border_radius=6)
            rendu = police.render(texte, True, "white")
            ecran.blit(rendu, rendu.get_rect(center=zone.center))


def _avertir(modele: WorldModel, carte: Carte, pas_latents: int) -> None:
    """Prévenir quand déplacer le point ne montrera pas ce qu'on attend."""
    if pas_latents == 0:
        print("ATTENTION : avec pas_latents = 0, l'image est réencodée à chaque pas. "
              "Le latent choisi à la souris est donc aussitôt oublié. Ajouter "
              "--pas-latents -1 pour jouer depuis ce latent.", flush=True)
    part = carte.part_reconstruite(modele)
    if part < 0.5:
        print(f"ATTENTION : cet AE reconstruit seulement {100 * part:.0f} % des états "
              "connus. L'image décodée ne correspondra pas aux points de la carte. "
              "Préférer un modèle entraîné avec losses.consistency ou "
              "losses.reconstruction.", flush=True)


def visualiser(jeu: str, nom: str, *, episodes: int = 100,
               racine: Path = CONFIG_DEFAUT.parent, pas_latents: int = 0,
               fenetre_decodee: bool = False, interact: bool = False,
               gris: bool = False, fps: int | None = None) -> None:
    """Afficher la simulation à gauche et le latent qu'elle utilise à droite.

    Avec `interact`, le point se déplace à la souris et l'image suit. `gris`
    choisit l'affichage de départ. Sans `fps`, garder la cadence de la collecte.
    """
    modele, meta = charger_world_model(jeu, nom, racine=racine / "results")
    dimension = modele.dynamique.dimension_latente
    if dimension != 2:
        raise ValueError(
            f"Visualisation réservée aux latents de 2 dimensions, ici {dimension}"
        )
    # Un modèle séquentiel lit tous les latents de l'historique, la carte un seul.
    exiger_mlp(modele.dynamique, "utils.latent_2d")
    dataset = DatasetEpisodes(
        racine / "data" / jeu / "datasets" / meta["dataset"], "entrainement"
    )
    match = charger(dataset.collecte / dataset.episodes[0]["fichier"],
                    inclure_images=False)
    depart = import_module(f"environments.{jeu}.jeu").creer_jeu(
        match.reglages, match.graine
    ).rendre()
    simulation = Simulation(
        modele, meta["vocabulaire"], meta["pixel_min"], meta["pixel_max"], pas_latents,
        fenetre_decodee,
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
        fps = fps or match.reglages.get("fps", 10)
        zone = pygame.Rect(10, CARTE + 5, cadre.width - 20, BANDEAU - 10)
        controles = Controles(zone, interact=interact, gris=gris)
        if interact:
            _avertir(modele, carte, pas_latents)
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
            controles.dessiner(ecran, police)
            pixels = (image.numpy() - float(simulation.pixel_min)) / etendue
            if controles.gris:
                pixels = simulation.sortie.clamp(0, 1).numpy()
            rendre(ecran.subsurface(cadre), pixels)
            horloge.tick(fps)
            evenements = pygame.event.get()
            if any(e.type == pygame.QUIT or (e.type == pygame.KEYDOWN
                                             and e.key == pygame.K_ESCAPE)
                   for e in evenements):
                return
            touches = [touche for touche in clavier.lire(evenements)
                       if touche in simulation.vocabulaire]
            cible = controles.lire(evenements, (cadre.width + place[0], place[1]))
            if cible is not None:
                point = carte.latent((cible[0] - cadre.width, cible[1]))
                image = simulation.placer(point)
            if controles.jeu_en_cours:
                image = simulation.step(touches)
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
    ajouter_options_simulation(analyseur)
    analyseur.add_argument("--interact", action="store_true",
                           help="Déplacer le point à la souris et décoder son image. "
                                "À utiliser avec --pas-latents différent de 0")
    analyseur.add_argument("--gris", action="store_true",
                           help="Commencer en niveaux de gris, avant l'arrondi")
    arguments = analyseur.parse_args()
    config = charger_config()
    pas_latents, fenetre_decodee = choisir_simulation(
        config, arguments.pas_latents, arguments.fenetre_decodee
    )
    try:
        jeu = arguments.jeu or config["experience"]["jeu"]
        visualiser(jeu, arguments.modele, pas_latents=pas_latents,
                   fenetre_decodee=fenetre_decodee, interact=arguments.interact,
                   gris=arguments.gris,
                   fps=config.get("jeux", {}).get(jeu, {}).get("fps"))
    except ValueError as erreur:
        analyseur.error(str(erreur))
