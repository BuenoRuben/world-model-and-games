"""Lancer une collecte pour le jeu sélectionné dans pipeline.toml."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from time import perf_counter

from utils.collecte import collecter_episodes
from utils.config import CONFIG_DEFAUT, charger_config
from utils.experience import demarrer_experience


def resumer(episodes: list[dict], secondes: float) -> dict:
    """Résumer les durées en pas et la proportion de pas où chaque touche apparaît."""
    longueurs = [episode["transitions"] for episode in episodes]
    pas = sum(longueurs)
    touches = Counter()
    totaux = Counter()
    for episode in episodes:
        touches.update(episode["comptes_touches"])
        totaux.update(episode["diagnostics"])
    return {
        "episodes": len(longueurs),
        "transitions": pas,
        "min_pas": min(longueurs),
        "moyenne_pas": pas / len(longueurs),
        "max_pas": max(longueurs),
        "secondes": secondes,
        "octets_npz": sum(episode["octets"] for episode in episodes),
        "diagnostics": dict(totaux),
        "frequences_touches": {
            touche: nombre / pas for touche, nombre in sorted(touches.items())
        },
    }


def collecter(chemin: Path = CONFIG_DEFAUT, *, nom: str = "_defaut") -> Path:
    """Archiver les paramètres et relier le manifeste aux résultats du lancement."""
    demande = charger_config(chemin)["experience"]
    racine = chemin.resolve().parent / demande["dossier_donnees"] / demande["jeu"]
    racine = racine / "collections"
    config, lancement = demarrer_experience(chemin, nom=nom, racine_associee=racine)
    experience = config["experience"]
    nom = experience["jeu"]
    module = import_module(f"environments.{nom}.controleur")
    parametres = module.Parametres(**config["collecte"].get(nom, {}))
    dossier = racine / lancement.name
    (lancement / "collecte.json").write_text(
        json.dumps(asdict(parametres), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cible = config["collecte"]["episodes"]
    print(f"{nom} | graine {experience['graine']} | {cible} épisodes")
    episodes = []
    pas = 0
    debut = dernier = perf_counter()
    for episode in collecter_episodes(config, dossier, parametres):
        episodes.append(episode)
        pas += episode["transitions"]
        maintenant = perf_counter()
        if maintenant - dernier >= 1 or len(episodes) == cible:
            progression = f"{len(episodes)}/{cible} épisodes | {pas} transitions"
            print(progression, flush=True)
            dernier = maintenant
    bilan = resumer(episodes, perf_counter() - debut)
    (lancement / "bilan.json").write_text(
        json.dumps(bilan, indent=2), encoding="utf-8"
    )
    print(f"Pas par épisode (min, moyenne, max) : {bilan['min_pas']}, "
          f"{bilan['moyenne_pas']:.1f}, {bilan['max_pas']}")
    for touche, valeur in bilan["diagnostics"].items():
        print(f"{touche} : {valeur}")
    print(f"{bilan['secondes']:.2f} s | {bilan['octets_npz'] / 1e6:.2f} Mo de NPZ")
    print(f"Bilan dans {lancement / 'bilan.json'}")
    manifeste = {"lancement": lancement.name, "jeu": nom, "episodes": episodes}
    (dossier / "manifeste.json").write_text(
        json.dumps(manifeste, indent=2), encoding="utf-8"
    )
    return dossier


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--nom", default="_defaut", help="Nom de la collecte")
    arguments = analyseur.parse_args()
    print(f"Épisodes enregistrés dans {collecter(nom=arguments.nom)}")
