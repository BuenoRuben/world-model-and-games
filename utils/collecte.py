"""Exécuter des épisodes complets sans fenêtre ni attente entre les pas."""

from collections import Counter
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from random import Random

from utils.enregistrement import Enregistreur


def graines_episodes(graine: int, nombre: int):
    """Tirer sans remise une graine de jeu et une de contrôleur par épisode."""
    graines = iter(Random(graine).sample(range(2**63 - 1), 2 * nombre))
    return zip(graines, graines)


def collecter_episodes(config: dict, dossier: Path, parametres):
    """Produire un fichier par épisode et signaler chaque sauvegarde à l'appelant."""
    experience = config["experience"]
    nom = experience["jeu"]
    reglages = config.get("jeux", {}).get(nom, {})
    creer_jeu = import_module(f"environnements.{nom}.jeu").creer_jeu
    controleur = import_module(f"environnements.{nom}.controleur").Controleur
    module = f"environnements.{nom}.diagnostics"
    observateur = import_module(module).Diagnostics if find_spec(module) else None
    graines = graines_episodes(experience["graine"], config["collecte"]["episodes"])
    for numero, (graine_jeu, graine_controleur) in enumerate(graines, start=1):
        jeu = creer_jeu(reglages, graine_jeu)
        agent = controleur(graine_controleur, parametres)
        episode = config | {"experience": experience | {"graine": graine_jeu}}
        enregistreur = Enregistreur(episode, jeu.rendre().numpy())
        diagnostics = observateur(jeu) if observateur else None
        termine = False
        while not termine:
            touches = agent.choisir_commande(jeu)
            image, termine = jeu.avancer(touches)
            enregistreur.ajouter(touches, image.numpy())
            if diagnostics:
                diagnostics.observer(jeu)
        chemin = enregistreur.sauvegarder(dossier / f"{numero:06d}.npz")
        yield {
            "fichier": chemin.name,
            "graine": graine_jeu,
            "graine_controleur": graine_controleur,
            "transitions": len(enregistreur.commandes),
            "octets": chemin.stat().st_size,
            "comptes_touches": Counter(
                touche for touches in enregistreur.commandes for touche in touches
            ),
            "diagnostics": diagnostics.resultat(jeu) if diagnostics else {},
        }
