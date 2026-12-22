"""Lire les archives antérieures à la francisation des formats."""

import json
from pathlib import Path


def traduire_cles(valeurs: dict, noms: dict) -> dict:
    """Traduire un niveau de clés en préservant les valeurs et leur ordre."""
    return {noms.get(cle, cle): valeur for cle, valeur in valeurs.items()}


def reglages_jeu(jeu: str, reglages: dict) -> dict:
    """Convertir les paramètres archivés de Pong sans charger le simulateur."""
    if jeu != "pong":
        return reglages
    return traduire_cles(reglages, {
        "width": "largeur", "height": "hauteur", "scale": "echelle",
        "points_to_win": "points_victoire", "max_episode_steps": "max_pas_episode",
        "score_height": "hauteur_score", "ball_size": "taille_balle",
        "paddle_width": "largeur_raquette", "paddle_height": "hauteur_raquette",
        "paddle_margin": "marge_raquette",
    })


def config_ancienne(config: dict) -> dict:
    """Relire une configuration archivée avant le renommage des paramètres."""
    for section in ("autoencodeur", "dynamique"):
        modele = config.get(section, {})
        for ancien, nouveau in (
            ("perte", "loss"), ("taux_apprentissage", "learning_rate"),
            ("taille_batch", "batch_size"), ("epoques", "epochs"),
        ):
            if ancien in modele:
                modele.setdefault(nouveau, modele.pop(ancien))
    if "experiment" not in config:
        return config
    config = traduire_cles(config, {
        "experiment": "experience", "games": "jeux", "recording": "enregistrement",
        "collection": "collecte", "dynamics": "dynamique",
        "autoencoder": "autoencodeur",
    })
    config["experience"] = traduire_cles(config["experience"], {
        "game": "jeu", "seed": "graine", "data_dir": "dossier_donnees",
        "results_dir": "dossier_resultats",
    })
    if "jeux" in config:
        config["jeux"] = {jeu: reglages_jeu(jeu, reglages)
                          for jeu, reglages in config["jeux"].items()}
    if "enregistrement" in config:
        config["enregistrement"] = traduire_cles(
            config["enregistrement"], {"save_frames": "sauvegarder_images"}
        )
    if "dataset" in config:
        config["dataset"] = traduire_cles(config["dataset"], {
            "split_seed": "graine_split", "train_fraction": "fraction_entrainement",
            "validation_fraction": "fraction_validation",
            "test_fraction": "fraction_test",
        })
    noms_modele = {
        "history_length": "longueur_historique", "latent_channels": "canaux_latents",
        "action_embedding_dim": "dimension_embedding_commande",
    }
    for section in ("autoencodeur", "dynamique"):
        if section in config:
            config[section] = traduire_cles(config[section], noms_modele)
    dynamique = config.get("dynamique", {})
    if "conv" in dynamique:
        dynamique["conv"] = traduire_cles(
            dynamique["conv"], {"hidden_channels": "canaux_caches"}
        )
    if "transformer" in dynamique:
        dynamique["transformer"] = traduire_cles(dynamique["transformer"], {
            "embedding_dim": "dimension_embedding", "layers": "couches",
            "heads": "tetes",
        })
    if "evaluation" in config:
        config["evaluation"] = traduire_cles(config["evaluation"], {
            "history_lengths": "longueurs_historiques",
            "training_fractions": "fractions_entrainement",
        })
    return config


def episode_ancien(episode: dict) -> dict:
    """Traduire une référence d'épisode en conservant les touches Pygame."""
    return traduire_cles(episode, {
        "file": "fichier", "seed": "graine", "controller_seed": "graine_controleur",
        "bytes": "octets", "key_counts": "comptes_touches",
    })


def lire_manifeste(dossier: Path) -> dict:
    """Lire un manifeste français ou convertir celui d'une ancienne collecte."""
    chemin = dossier / "manifeste.json"
    if chemin.is_file():
        return json.loads(chemin.read_text(encoding="utf-8"))
    ancien = json.loads((dossier / "manifest.json").read_text(encoding="utf-8"))
    manifeste = traduire_cles(ancien, {"game": "jeu", "run": "lancement"})
    manifeste["episodes"] = [episode_ancien(episode) for episode in ancien["episodes"]]
    return manifeste


def lire_partitions(dossier: Path) -> tuple[dict, str, str]:
    """Lire les indices et déterminer le dossier et la clé des commandes."""
    chemin = dossier / "partitions.json"
    if chemin.is_file():
        return json.loads(chemin.read_text(encoding="utf-8")), "commandes", "commandes"
    ancien = json.loads((dossier / "splits.json").read_text(encoding="utf-8"))
    metadonnees = traduire_cles(ancien, {
        "collection": "collecte", "history_length": "longueur_historique",
        "keys": "touches", "frame_shape": "forme_image", "splits": "partitions",
        "game": "jeu", "split_seed": "graine_split",
    })
    metadonnees["partitions"] = {
        "entrainement" if partition == "train" else partition:
        [episode_ancien(episode) for episode in episodes]
        for partition, episodes in ancien["splits"].items()
    }
    return metadonnees, "actions", "actions"
