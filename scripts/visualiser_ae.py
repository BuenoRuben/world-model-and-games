"""Comparer les historiques du dataset aux sorties d’un AE sauvegardé."""

import argparse
from pathlib import Path

import pygame

from utils.config import CONFIG_DEFAUT
from utils.visionneuse_ae import Visionneuse
from utils.visualisation_ae import PARTITIONS, SourceAE


def visualiser(chemin=CONFIG_DEFAUT, modele=None, split="test", episode=1, fps=None):
    """Ouvrir la visionneuse en pause et limiter les recalculs aux changements."""
    source = SourceAE(chemin)
    cadence = source.fps if fps is None else fps
    if not 1 <= cadence <= 9999:
        raise ValueError("FPS attendus entre 1 et 9999")
    pygame.display.init()
    try:
        pygame.font.init()
        w, h = pygame.display.get_desktop_sizes()[0]
        taille = (max(940, min(1240, w - 80)), max(620, min(840, h - 100)))
        ecran = pygame.display.set_mode(taille, pygame.RESIZABLE)
        pygame.display.set_caption(f"Reconstructions AE   ·   {source.dossier.name}")
        vue = Visionneuse(source, modele or source.nom, split, episode, cadence)
        horloge = pygame.time.Clock()
        actif = True
        while actif:
            vue.dessiner(ecran)
            pygame.display.flip()
            # En pause, attendre une action plutôt que redessiner en continu.
            if vue.pause:
                evenements = [pygame.event.wait(), *pygame.event.get()]
                horloge.tick()
                delta = 0.
            else:
                delta = horloge.tick(max(60, vue.nav.fps)) / 1000
                evenements = pygame.event.get()
            try:
                for ev in evenements:
                    if ev.type == pygame.VIDEORESIZE and (ev.w < 940 or ev.h < 620):
                        taille = max(940, ev.w), max(620, ev.h)
                        ecran = pygame.display.set_mode(taille, pygame.RESIZABLE)
                    if not vue.traiter(ev):
                        actif = False
                        break
                if actif:
                    vue.avancer(delta)
            except (ValueError, OSError, RuntimeError, KeyError) as erreur:
                vue.pause = True
                vue.alerte = str(erreur)
    finally:
        pygame.display.quit()


def main():
    """Lire les surcharges de la session sans réécrire la configuration."""
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--config", type=Path, default=CONFIG_DEFAUT)
    analyseur.add_argument("--modele", help="Nom exact du dossier de poids")
    analyseur.add_argument("--split", choices=PARTITIONS, default="test")
    analyseur.add_argument("--episode", type=int, default=1)
    analyseur.add_argument("--fps", type=int)
    args = analyseur.parse_args()
    try:
        visualiser(args.config, args.modele, args.split, args.episode, args.fps)
    except (ValueError, OSError, RuntimeError, KeyError) as erreur:
        analyseur.error(str(erreur))


if __name__ == "__main__":
    main()
