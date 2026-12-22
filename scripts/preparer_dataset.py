"""Préparer les partitions d'une collecte pour l'apprentissage."""

import argparse
import json
import os
from pathlib import Path

from utils.config import CONFIG_DEFAUT, charger_config
from utils.dataset import preparer_commandes, repartir_episodes
from utils.experience import dossier_nomme
from utils.formats import lire_manifeste


def preparer_dataset(collecte: Path, nom: str = "_defaut",
                     chemin: Path = CONFIG_DEFAUT) -> Path:
    """Enregistrer les partitions avec des références vers les épisodes d'origine."""
    config = charger_config(chemin)
    experience = config["experience"]
    racine = chemin.resolve().parent / experience["dossier_donnees"] / experience["jeu"]
    if not collecte.is_dir():
        nom_collecte = collecte
        collecte = racine / "collections" / nom_collecte
        if not collecte.is_dir():
            ancienne_racine = chemin.resolve().parent / "data" / experience["jeu"]
            collecte = ancienne_racine / "collections" / nom_collecte
    collecte = collecte.resolve()
    manifeste = lire_manifeste(collecte)
    if manifeste["jeu"] != experience["jeu"]:
        raise ValueError("Le jeu de la collecte diffère du jeu configuré")
    reglages = config["dataset"]
    graine = reglages.get("graine_split", experience["graine"])
    partitions = repartir_episodes(manifeste["episodes"], reglages, graine)
    dossier = dossier_nomme(racine / "datasets", nom)
    caracteristiques = preparer_commandes(
        collecte, dossier, manifeste["episodes"], manifeste["jeu"]
    )
    partitions = {
        "version": 2,
        "longueur_historique": config["dynamique"]["longueur_historique"],
        **caracteristiques,
        "collecte": os.path.relpath(collecte, dossier),
        "jeu": manifeste["jeu"],
        "graine_split": graine,
        "fractions": {touche: valeur for touche, valeur in reglages.items()
                      if touche.startswith("fraction_")},
        "partitions": {
            split: [
                {cle: ligne[cle] for cle in ("fichier", "graine", "transitions")}
                for ligne in lignes
            ]
            for split, lignes in partitions.items()
        },
    }
    (dossier / "pipeline.toml").write_bytes(chemin.read_bytes())
    (dossier / "partitions.json").write_text(
        json.dumps(partitions, indent=2), encoding="utf-8"
    )
    for split, lignes in partitions["partitions"].items():
        pas = sum(ligne["transitions"] for ligne in lignes)
        print(f"{split} : {len(lignes)} épisodes, {pas} transitions")
    return dossier


def main() -> None:
    """Sélectionner la collecte et choisir le nom du nouveau dataset."""
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--collecte", type=Path, required=True)
    analyseur.add_argument("--nom", default="_defaut")
    arguments = analyseur.parse_args()
    print(f"Dataset préparé dans {preparer_dataset(arguments.collecte, arguments.nom)}")


if __name__ == "__main__":
    main()
