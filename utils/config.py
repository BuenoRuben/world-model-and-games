"""Chargement des paramètres communs aux expériences."""

import math
import tomllib
from pathlib import Path

from utils.formats import config_ancienne

CONFIG_DEFAUT = Path(__file__).resolve().parents[1] / "pipeline.toml"
ENVIRONNEMENTS = CONFIG_DEFAUT.parent / "environnements"


def jeux_disponibles() -> list[str]:
    """Lister les jeux dans un ordre stable, sans charger le TOML."""
    return sorted(
        dossier.name for dossier in ENVIRONNEMENTS.iterdir()
        if dossier.is_dir() and not dossier.name.startswith((".", "_"))
    )


def charger_config(chemin: str | Path = CONFIG_DEFAUT) -> dict:
    """Lire le TOML et vérifier les paramètres communs avant une expérience."""
    return analyser_config(Path(chemin).read_bytes())


def analyser_config(contenu: bytes) -> dict:
    """Valider les mêmes octets que ceux archivés pour une expérience."""
    config = config_ancienne(tomllib.loads(contenu.decode("utf-8")))

    jeu = config["experience"]["jeu"]
    if not isinstance(jeu, str) or jeu not in jeux_disponibles():
        raise ValueError(f"Jeu inconnu : {jeu}")

    if "collecte" in config:
        episodes = config["collecte"].get("episodes")
        if type(episodes) is not int or episodes < 1:
            raise ValueError("collecte.episodes doit être un entier positif")

    historique = config["dynamique"]["longueur_historique"]
    if type(historique) is not int or historique < 1:
        raise ValueError("longueur_historique doit être un entier positif")

    graine_split = config["dataset"].get("graine_split", config["experience"]["graine"])
    if type(graine_split) is not int:
        raise ValueError("dataset.graine_split doit être un entier")

    fractions = [
        config["dataset"][f"fraction_{split}"]
        for split in ("entrainement", "validation", "test")
    ]
    if not all(type(x) in (int, float) and 0 <= x <= 1 for x in fractions):
        raise ValueError("Chaque proportion doit être comprise entre 0 et 1")
    if not math.isclose(sum(fractions), 1):
        raise ValueError("La somme des proportions doit être égale à 1")

    return config
