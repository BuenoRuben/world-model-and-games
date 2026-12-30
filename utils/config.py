"""Chargement des paramètres communs aux expériences."""

import math
import tomllib
from argparse import ArgumentParser, BooleanOptionalAction
from pathlib import Path
from typing import NamedTuple

from utils.formats import config_ancienne
from utils.losses import lire_loss_sequence, lire_losses
from utils.optimisation import verifier_optimisation
from utils.ponderation import calculer_poids, lire_ponderation

CONFIG_DEFAUT = Path(__file__).resolve().parents[1] / "pipeline.toml"
ENVIRONNEMENTS = CONFIG_DEFAUT.parent / "environments"


class Gels(NamedTuple):
    """Vitesse d'apprentissage de chaque partie avec la dynamique : 1 - gel."""

    encodeur: float
    decodeur: float
    dynamique: float


def lire_gels(config: dict) -> Gels:
    """Lire le gel de chaque partie : 0 apprend normalement, 1 ne change pas.

    Sans réglage, l'AE et une dynamique chargée sont figés.
    """
    if "gel_autoencodeur" in config.get("entrainement", {}):
        raise ValueError("entrainement.gel_autoencodeur est remplacé par gel dans "
                         "[autoencodeur.encodeur], [autoencodeur.decodeur] et "
                         "[dynamique]")
    ae, dynamique = config.get("autoencodeur", {}), config.get("dynamique", {})
    nouvelle = dynamique.get("mode", "creation") == "creation"
    gels = Gels(
        ae.get("encodeur", {}).get("gel", 1), ae.get("decodeur", {}).get("gel", 1),
        dynamique.get("gel", 0 if nouvelle else 1),
    )
    noms = ("autoencodeur.encodeur", "autoencodeur.decodeur", "dynamique")
    for nom, gel in zip(noms, gels):
        if type(gel) not in (int, float) or not 0 <= gel <= 1:
            raise ValueError(f"{nom}.gel doit être entre 0 et 1")
    if nouvelle and gels.dynamique:
        raise ValueError("dynamique.gel doit valoir 0 en creation : ses poids de "
                         "départ sont aléatoires")
    return gels


def verifier_pas_latents(valeur: int) -> int:
    """Accepter 0, un nombre de pas, ou -1 pour ne jamais repasser par une image."""
    if type(valeur) is not int or valeur < -1:
        raise ValueError(f"pas_latents doit être un entier, au moins -1 : {valeur}")
    return valeur


def ajouter_options_simulation(analyseur: ArgumentParser) -> None:
    """Permettre de remplacer [simulation] en ligne de commande."""
    analyseur.add_argument("--pas-latents", type=int,
                           help="Remplacer simulation.pas_latents, -1 pour ne jamais "
                                "repasser par une image")
    analyseur.add_argument("--fenetre-decodee", action=BooleanOptionalAction,
                           help="Remplacer simulation.fenetre_decodee")


def choisir_simulation(config: dict, pas_latents: int | None,
                       fenetre_decodee: bool | None) -> tuple[int, bool]:
    """Préférer la ligne de commande, puis le TOML, puis les valeurs par défaut."""
    section = config.get("simulation", {})
    if pas_latents is None:
        pas_latents = section.get("pas_latents", 0)
    if fenetre_decodee is None:
        fenetre_decodee = section.get("fenetre_decodee", False)
    return pas_latents, fenetre_decodee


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

    if "autoencodeur" in config:
        ae = config["autoencodeur"]
        ae.setdefault("encodage", "conjoint")
        ae.setdefault("mode", "creation")
        ae.setdefault("nom", "_defaut")
        ae.setdefault("patience", 5)
    if "sequence" in config:
        config["sequence"].setdefault("nom", "_defaut")
        config["sequence"].setdefault("patience", 5)
    if "dynamique" in config:
        config["dynamique"].setdefault("mode", "creation")
        config["dynamique"].setdefault("nom", "_defaut")
        config["dynamique"].setdefault("patience", 5)

    jeu = config["experience"]["jeu"]
    if not isinstance(jeu, str) or jeu not in jeux_disponibles():
        raise ValueError(f"Jeu inconnu : {jeu}")

    if "collecte" in config:
        episodes = config["collecte"].get("episodes")
        if type(episodes) is not int or episodes < 1:
            raise ValueError("collecte.episodes doit être un entier positif")

    historique = config["dataset"].get(
        "longueur_historique", config.get("dynamique", {}).get("longueur_historique")
    )
    config["dataset"]["longueur_historique"] = historique
    if type(historique) is not int or historique < 1:
        raise ValueError("longueur_historique doit être un entier positif")

    graine_split = config["dataset"].get("graine_split", config["experience"]["graine"])
    if type(graine_split) is not int:
        raise ValueError("dataset.graine_split doit être un entier")

    simulation = config.get("simulation", {})
    verifier_pas_latents(simulation.get("pas_latents", 0))
    if type(simulation.get("fenetre_decodee", False)) is not bool:
        raise ValueError("simulation.fenetre_decodee doit être true ou false")
    limite = simulation.get("pas_simulation", 200)
    if type(limite) is not int or limite < 1:
        raise ValueError("simulation.pas_simulation doit être un entier positif")

    fractions = [
        config["dataset"][f"fraction_{split}"]
        for split in ("entrainement", "validation", "test")
    ]
    if not all(type(x) in (int, float) and 0 <= x <= 1 for x in fractions):
        raise ValueError("Chaque proportion doit être comprise entre 0 et 1")
    if not math.isclose(sum(fractions), 1):
        raise ValueError("La somme des proportions doit être égale à 1")

    return config


def dossier_entrainement(config: dict, chemin: Path = CONFIG_DEFAUT) -> Path:
    """Vérifier les réglages propres à l'apprentissage et localiser le dataset."""
    reglage = config.get("entrainement", {})
    graine = reglage.get("graine")
    if type(graine) is not int or not 0 <= graine < 2**64:
        raise ValueError("entrainement.graine doit être un entier non signé de 64 bits")
    if reglage.get("device") not in ("auto", "cpu", "cuda"):
        raise ValueError("entrainement.device doit être auto, cpu ou cuda")
    if "sequence" in config:
        lire_loss_sequence(config)
    else:
        lire_losses(config)
    gels = lire_gels(config)
    melanges = reglage.get("episodes_melanges", 1)
    if type(melanges) is not int or melanges < 1:
        raise ValueError("entrainement.episodes_melanges doit être un entier positif")
    if type(reglage.get("charger_en_memoire", False)) is not bool:
        raise ValueError("entrainement.charger_en_memoire doit être true ou false")
    pas_latents = verifier_pas_latents(reglage.get("pas_latents", 0))
    if pas_latents == -1 and config.get("dynamique", {}).get("batch_size") != -1:
        raise ValueError("entrainement.pas_latents = -1 déroule des parties et "
                         "exige dynamique.batch_size = -1, soit une partie par batch")
    # Avec -1, le nombre de pas dépend de la partie : en essayer un petit.
    nombre = 2 if pas_latents == -1 else pas_latents + 1
    calculer_poids(lire_ponderation(reglage), nombre)
    bruit = reglage.get("bruit_latent", 0)
    if type(bruit) not in (int, float) or not math.isfinite(bruit) or bruit < 0:
        raise ValueError("entrainement.bruit_latent doit être fini, positif ou nul")
    if reglage.get("echelle_bruit", "commune") not in ("commune", "coordonnee"):
        raise ValueError("entrainement.echelle_bruit doit être commune ou coordonnee")
    # Les réglages d'optimisation ne concernent que les modèles à entraîner.
    sections = ("autoencodeur", "dynamique")
    if "sequence" in config:
        # Ce modèle s'entraîne seul, même si le TOML décrit aussi un AE.
        sections = ("sequence",)
        if config["sequence"].get("batch_size") == -1:
            raise ValueError("sequence.batch_size compte des parties entières et doit "
                             "être un entier positif")
    for section in sections:
        modele = config.get(section, {})
        # Un modèle chargé apprend encore si une de ses parties n'est pas figée. Les
        # réglages de la dynamique servent aussi à l'AE qui apprend avec elle.
        gel = min(gels) if section == "dynamique" else min(gels[:2])
        if (section != "sequence" and gel == 1
                and modele.get("mode", "creation") != "creation"):
            continue
        if modele.get("batch_size") == -1 and melanges > 1:
            raise ValueError(f"{section}.batch_size = -1 met une partie dans chaque "
                             "batch et exige entrainement.episodes_melanges = 1")
        for cle in ("batch_size", "epochs", "patience"):
            if cle == "batch_size" and modele.get(cle) == -1:
                continue
            if type(modele.get(cle)) is not int or modele[cle] < 1:
                raise ValueError(f"{section}.{cle} doit être un entier positif")
        taux = modele.get("learning_rate")
        if type(taux) not in (int, float) or not math.isfinite(taux) or taux <= 0:
            raise ValueError(f"{section}.learning_rate doit être fini et positif")
        try:
            verifier_optimisation(modele)
        except (KeyError, ValueError) as erreur:
            raise ValueError(f"{section}.optimizer : {erreur}") from erreur

    return dossier_dataset(config, chemin)


def dossier_dataset(config: dict, chemin: Path) -> Path:
    """Localiser les données sans imposer les réglages de l’optimiseur en lecture."""
    reglage = config.get("entrainement", {})
    nom = reglage.get("dataset")
    if (not isinstance(nom, str) or not nom or Path(nom).name != nom
            or nom in (".", "..") or ":" in nom):
        raise ValueError("entrainement.dataset doit être un nom de dossier simple")
    experience = config["experience"]
    racine = chemin.resolve().parent / experience["dossier_donnees"]
    dossier = racine / experience["jeu"] / "datasets" / nom
    if not dossier.is_dir():
        raise FileNotFoundError(f"Dataset introuvable : {dossier}")
    return dossier
