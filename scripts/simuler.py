"""Jouer au clavier dans les prédictions d'un world model sauvegardé."""

import argparse
from importlib import import_module
from pathlib import Path

from utils.config import CONFIG_DEFAUT, charger_config
from utils.device import choisir_device
from utils.fenetre_simulation import jouer_simulation
from utils.simulation import Simulation


def simuler(modele: str, chemin: Path = CONFIG_DEFAUT, *, device: str = "cpu",
            pas_latents: int | None = None) -> None:
    """Dessiner l'image de départ avec le vrai jeu, puis ne plus l'utiliser.

    `pas_latents` remplace le réglage du TOML s'il est fourni.
    """
    config = charger_config(chemin)
    experience = config["experience"]
    nom = experience["jeu"]
    reglages = config.get("jeux", {}).get(nom, {})
    racine = Path(chemin).resolve().parent / experience["dossier_resultats"]
    if pas_latents is None:
        pas_latents = config.get("simulation", {}).get("pas_latents", 0)
    simulation = Simulation.charger(nom, modele, choisir_device(device), racine=racine,
                                    pas_latents=pas_latents)
    creer_jeu = import_module(f"environments.{nom}.jeu").creer_jeu
    depart = creer_jeu(reglages, experience["graine"]).rendre()
    affichage = {cle: reglages[cle] for cle in ("fps", "echelle") if cle in reglages}
    jouer_simulation(simulation, depart, **affichage)


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--modele", required=True,
                           help="Nom d'un dossier de results/<jeu>/world_models/")
    analyseur.add_argument("--config", type=Path, default=CONFIG_DEFAUT)
    analyseur.add_argument("--device", default="cpu", help="cpu, cuda ou auto")
    analyseur.add_argument("--pas-latents", type=int,
                           help="Remplacer simulation.pas_latents, -1 pour ne jamais "
                                "repasser par une image")
    arguments = analyseur.parse_args()
    simuler(arguments.modele, arguments.config, device=arguments.device,
            pas_latents=arguments.pas_latents)
