"""Entraîner un AE et une dynamique, ou un modèle à mémoire, sur un dataset préparé.

Une section [sequence] dans le TOML choisit le modèle à mémoire.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import torch

from models.autoencoders import AutoencodeurConvolutif, charger_autoencodeur
from models.autoencoders.chargement import dossier_autoencodeur
from models.chargement import charger_dynamique, ecrire_world_model
from models.dynamiques import MLP
from models.sauvegarde import sauvegarder_poids
from models.world_model import WorldModel
from utils.config import (
    CONFIG_DEFAUT, charger_config, dossier_dataset, dossier_entrainement, lire_gels,
)
from utils.custom import charger_fonction
from utils.dataset import DatasetEpisodes
from utils.device import choisir_device
from utils.experience import demarrer_experience, dossier_nomme
from utils.losses import lire_loss_sequence, lire_losses
from utils.sequence import creer_sequence

SECTIONS = ("autoencodeur", "dynamique")


class Sorties(NamedTuple):
    """Dossiers des réseaux créés ou chargés, et du world model qui les nomme."""

    autoencodeur: Path
    dynamique: Path
    world_model: Path | None


def _partition(dossier: Path, jeu: str, split: str) -> DatasetEpisodes:
    """Refuser un dataset incompatible ou une partition demandée vide."""
    dataset = DatasetEpisodes(dossier, split)
    if dataset.jeu != jeu:
        raise ValueError(f"Dataset de {dataset.jeu}, jeu attendu : {jeu}")
    if not len(dataset):
        raise ValueError(f"Partition vide : {split}")
    return dataset


def _valeur(valeur: float | None) -> str:
    """Rendre visibles les mesures absentes, notamment la BCE hors domaine."""
    return "N/D" if valeur is None else f"{valeur:.6f}"


def _afficher_mesures(nom: str, mesures: dict) -> None:
    """Présenter les trois métriques d'une comparaison sur une partition."""
    valeurs = " | ".join(f"{k.upper()} {_valeur(v)}" for k, v in mesures.items())
    print(f"{nom} | {valeurs}", flush=True)


def _avertir_nouvel_ae(dynamique: str, autoencodeur: str) -> None:
    """Rendre visible un assemblage permis mais privé de sens a priori."""
    print("\n".join((
        "=" * 72,
        "ATTENTION : NOUVEL AE AVEC UNE ANCIENNE DYNAMIQUE",
        f"La dynamique {dynamique} a appris avec les latents de l'AE {autoencodeur}.",
        "Un nouvel AE organise ses latents autrement : les images prédites",
        "n'auront probablement aucun sens. La dynamique n'est pas réentraînée.",
        "Pour l'adapter à ce nouvel AE, choisir dynamique.gel = 0.",
        "=" * 72,
    )), flush=True)


def _meta(dossier: Path) -> dict:
    """Lire les métadonnées d'une expérience."""
    return json.loads((dossier / "metadonnees.json").read_text(encoding="utf-8"))


def _verifier_donnees(meta: dict, donnees: DatasetEpisodes, composant: str) -> None:
    """Exiger des images compatibles et signaler des données différentes."""
    if (donnees.forme_image != tuple(meta["forme_image"])
            or donnees.longueur_historique != meta["longueur_historique"]
            or donnees.pixel_min != meta["pixel_min"]
            or donnees.pixel_max != meta["pixel_max"]):
        raise ValueError("Dataset incompatible avec les dimensions ou les pixels")
    if "vocabulaire" in meta and donnees.vocabulaire != meta["vocabulaire"]:
        raise ValueError("Dataset incompatible avec les touches de la dynamique")
    actuel = (donnees.dossier.name, donnees.collecte.resolve().name)
    if (meta["dataset"], meta["collecte"]) != actuel:
        print(f"ATTENTION : {composant} appris sur le dataset {meta['dataset']} "
              f"(collecte {meta['collecte']}). Des exemples évalués ici ont pu "
              "servir à son entraînement.", flush=True)


def _archiver_contexte(sortie: Path, train: DatasetEpisodes, modele: torch.nn.Module,
                       device: torch.device, graine: int, test_final: bool,
                       **details) -> None:
    """Compléter la trace de l'expérience avec les paramètres réellement utilisés."""
    contexte = _meta(sortie)
    contexte.update(
        version_modele=1, jeu=train.jeu, pixel_min=train.pixel_min,
        pixel_max=train.pixel_max,
        dataset=train.dossier.name, collecte=train.collecte.resolve().name,
        longueur_historique=train.longueur_historique, forme_image=train.forme_image,
        graine_entrainement=graine, device=str(device), torch=torch.__version__,
        parametres=sum(p.numel() for p in modele.parameters()),
        test_final=test_final, **details,
    )
    chemin = sortie / "metadonnees.json"
    chemin.write_text(json.dumps(contexte, indent=2) + "\n", encoding="utf-8")


def _charger_metrique(reglages: dict):
    """Lier la métrique choisie à ses réglages, ou None pour la loss."""
    chemin = reglages.get("metrique_early_stopping", "loss")
    if chemin == "loss":
        return None
    fonction = charger_fonction(chemin)
    return lambda modele, dataset: fonction(modele, dataset, reglages)


def _ecrire_bilan(sortie: Path, bilan: dict) -> None:
    """Écrire une ligne par époque sans perdre les précédentes en cas d'arrêt."""
    chemin = sortie / "metriques.csv"
    with chemin.open("a", encoding="utf-8", newline="") as fichier:
        csv_sortie = csv.writer(fichier)
        if bilan["epoch"] == 0:
            csv_sortie.writerow(["epoch", "train_loss", "val_bce", "val_mse",
                                 "val_mae", "secondes", "learning_rate",
                                 "train_reconstruction", "train_consistency",
                                 *([] if bilan["score"] is None else ["score"])])
        mesures = bilan["modele"]
        csv_sortie.writerow([bilan["epoch"], bilan["train_loss"], mesures["bce"],
                             mesures["mse"], mesures["mae"], bilan["secondes"],
                             bilan["learning_rate"],
                             bilan.get("train_reconstruction"),
                             bilan.get("train_consistency"),
                             *([] if bilan["score"] is None else [bilan["score"]])])


def _ecrire_json(chemin: Path, contenu: dict) -> None:
    """Enregistrer des mesures lisibles."""
    chemin.write_text(json.dumps(contenu, indent=2) + "\n", encoding="utf-8")


def _entrainer(modele: WorldModel, train, validation, config: dict,
               sorties: dict, world_model: Path | None, metrique=None) -> None:
    """Afficher et archiver les bilans de chaque composant entraîné."""
    debut = dernier = perf_counter()
    courant, epoch, total = None, 0, 0

    def progression(numero: int) -> None:
        """Estimer le temps restant de l'époque à partir des batchs terminés."""
        nonlocal dernier
        maintenant = perf_counter()
        if maintenant - dernier >= 2 or numero == total:
            restant = (maintenant - debut) * (total - numero) / numero
            print(f"Époque {epoch}/{config[courant]['epochs']} | "
                  f"batch {numero}/{total} | reste environ {restant:.0f} s "
                  "avant validation", flush=True)
            dernier = maintenant

    def terminer(composant: str, dernier_bilan: dict) -> None:
        """Signaler l'arrêt anticipé et l'époque retenue."""
        if dernier_bilan["epoch"] < config[composant]["epochs"]:
            print(f"Arrêt anticipé après {dernier_bilan['epoch']} époques")
        print(f"Meilleurs poids à l'époque {dernier_bilan['meilleure_epoque']}")

    # Le world model n'est utilisable qu'avec les poids du dernier réseau entraîné.
    gels = lire_gels(config)
    final = "dynamique" if min(gels) < 1 else "autoencodeur"
    ae_adapte = min(gels[:2]) < 1
    losses = lire_losses(config)
    fonctions = {"autoencodeur": losses.reconstruction, "dynamique": losses.prediction}
    precedent = None
    for composant, bilan in modele.entrainer(
        train, validation, config, progression, metrique
    ):
        sortie = sorties[composant]
        reglages = config[composant]
        if composant != courant:
            if courant is not None:
                terminer(courant, precedent)
            courant = composant
            pas_latents = config["entrainement"].get("pas_latents", 0)
            longueur = 1
            if composant == "dynamique":
                longueur = -1 if pas_latents == -1 else pas_latents + 1
            total = train.compter_batchs(reglages["batch_size"], longueur)
            print(f"--- {composant} | {reglages['optimizer']} | "
                  f"{fonctions[composant]} | lr {reglages['learning_rate']}"
                  f" | batch {reglages['batch_size']} | epochs {reglages['epochs']}")
            print(f"Résultats dans {sortie}", flush=True)
            if composant == "dynamique":
                simulation = config.get("simulation", {}).get("pas_latents", 0)
                print(f"pas_latents : {pas_latents} à l'entraînement, "
                      f"{simulation} en simulation", flush=True)
                print("gel : " + ", ".join(
                    f"{nom} {gel}" for nom, gel in gels._asdict().items()), flush=True)
                if ae_adapte:
                    print(f"AE sauvegardé dans {sorties['autoencodeur']}", flush=True)
        _ecrire_bilan(sortie, bilan)
        epoch = bilan["epoch"]
        # À l'époque 0, seule une reprise a déjà un score à battre.
        if (epoch == bilan["meilleure_epoque"]
                and bilan["meilleure_validation"] is not None):
            sauvegarder_poids(getattr(modele, composant), sortie, bilan)
            if composant == "dynamique" and ae_adapte:
                # Les deux réseaux ont changé, leurs poids vont ensemble.
                sauvegarder_poids(modele.autoencodeur, sorties["autoencodeur"], bilan)
            if composant == final:
                ecrire_world_model(world_model, sorties["autoencodeur"].name,
                                   sorties["dynamique"].name)
        if epoch == 0:
            references = {nom: mesures for nom, mesures in bilan.items()
                          if isinstance(mesures, dict) and nom != "modele"}
            _ecrire_json(sortie / "references_validation.json", references)
            for nom, mesures in references.items():
                _afficher_mesures(nom.capitalize(), mesures)
        print(f"Époque {epoch}/{reglages['epochs']} | {bilan['secondes']:.1f} s | "
              f"train loss {_valeur(bilan['train_loss'])}")
        _afficher_mesures("Validation", bilan["modele"])
        if bilan["score"] is not None:
            print(f"Score d'early stopping | {bilan['score']:.4f}", flush=True)
        precedent = bilan
        epoch += 1
        debut = dernier = perf_counter()
    if courant is not None:
        terminer(courant, precedent)


def _entrainer_sequence(chemin: Path, config: dict, test_final: bool) -> Path:
    """Créer un modèle à mémoire et garder les poids de sa meilleure époque."""
    reglages = config["sequence"]
    communs = config["entrainement"]
    jeu = config["experience"]["jeu"]
    dossier = dossier_entrainement(config, chemin)
    device = choisir_device(communs["device"])
    metrique = _charger_metrique(reglages)
    donnees = {}
    for split in ("entrainement", "validation", *(["test"] if test_final else [])):
        donnees[split] = _partition(dossier, jeu, split)
        donnees[split].charger_en_memoire = communs.get("charger_en_memoire", False)
        # Refuser des longueurs différentes avant de créer un dossier.
        next(donnees[split].batchs_parties(1))
    train, validation = donnees["entrainement"], donnees["validation"]
    torch.manual_seed(communs["graine"])
    modele = creer_sequence(
        reglages, train.forme_image, len(train.vocabulaire)
    ).to(device)
    _, sortie = demarrer_experience(
        chemin, nom=reglages["nom"], sous_dossier=Path(jeu) / "sequences",
    )
    _archiver_contexte(
        sortie, train, modele, device, communs["graine"], test_final,
        vocabulaire=train.vocabulaire,
        metrique_early_stopping=reglages.get("metrique_early_stopping", "loss"),
    )
    loss = lire_loss_sequence(config)
    print(f"--- {reglages['classe']} {reglages.get('classe_params', {})} | {loss} | "
          f"lr {reglages['learning_rate']} | {device}\n"
          f"Dataset {dossier.name} | {len(train.episodes)} parties d'entraînement, "
          f"{len(validation.episodes)} de validation, {reglages['batch_size']} par "
          f"batch\nRésultats dans {sortie}", flush=True)
    # Seuls la graine et la loss sont communs : le bruit porte sur les latents d'un AE.
    for bilan in modele.entrainer(
        train, validation, reglages, {"graine": communs["graine"], "loss": loss},
        metrique=metrique,
    ):
        _ecrire_bilan(sortie, bilan)
        epoch = bilan["epoch"]
        if epoch and epoch == bilan["meilleure_epoque"]:
            sauvegarder_poids(modele, sortie, bilan)
        score = "" if bilan["score"] is None else f" | score {bilan['score']:.4f}"
        mesures = bilan["modele"]
        print(f"Époque {epoch}/{reglages['epochs']} | {bilan['secondes']:.1f} s | "
              f"train {_valeur(bilan['train_loss'])} | "
              f"val BCE {_valeur(mesures['bce'])} | "
              f"val MAE {_valeur(mesures['mae'])}{score}", flush=True)
    if epoch < reglages["epochs"]:
        print(f"Arrêt anticipé après {epoch} époques")
    print(f"Meilleurs poids à l'époque {bilan['meilleure_epoque']}")
    if test_final:
        resultats = modele.evaluer(donnees["test"], reglages["batch_size"])
        _afficher_mesures("Test modele", resultats["modele"])
        if metrique is not None:
            resultats["score"] = metrique(modele.eval(), donnees["test"])
            print(f"Test score | {resultats['score']:.4f}")
        _ecrire_json(sortie / "test.json", resultats)
    return sortie


def entrainer(chemin: Path = CONFIG_DEFAUT, *, test_final: bool = False,
              validation_seule: bool = False) -> Sorties | Path:
    """Créer ou charger les deux réseaux, le test restant une demande explicite.

    `mode` dit d'où viennent les poids, `gel` dit quelles parties apprennent. Un
    réseau chargé dont le gel est inférieur à 1 continue d'apprendre dans une copie,
    l'original reste intact. Si tout est chargé et gelé, rien n'est entraîné. Une
    dynamique chargée exige l'AE avec lequel elle a appris, sauf si l'AE est créé :
    sans apprentissage commun, cet assemblage donne un avertissement.

    Avec une section [sequence], seul un modèle à mémoire est entraîné, et son
    dossier est renvoyé.
    """
    config = charger_config(chemin)
    if "sequence" in config:
        if validation_seule:
            raise ValueError("--validation ne prend pas encore en charge [sequence]")
        return _entrainer_sequence(chemin, config, test_final)
    ae = config["autoencodeur"]
    dynamique = config["dynamique"]
    if test_final and validation_seule:
        raise ValueError("Choisir une seule partition à évaluer")
    for section in SECTIONS:
        if config[section]["mode"] not in ("creation", "chargement"):
            raise ValueError(f"{section}.mode doit être creation ou chargement")
    creer_ae = ae["mode"] == "creation"
    creer_dynamique = dynamique["mode"] == "creation"
    if validation_seule and (creer_ae or creer_dynamique):
        raise ValueError("--validation exige les deux modèles en mode chargement")
    gels = lire_gels(config)
    # Phase où l'encodeur, le décodeur et la dynamique non gelés apprennent ensemble.
    commun = not validation_seule and min(gels) < 1
    entrainement = creer_ae or commun
    split = "validation" if validation_seule else "test" if test_final else None

    jeu = config["experience"]["jeu"]
    racine = Path(chemin).resolve().parent / config["experience"]["dossier_resultats"]
    reglage = config["entrainement"]
    device = choisir_device(reglage["device"])

    metrique = (
        _charger_metrique({**dynamique, **config.get("simulation", {})})
        if commun else None
    )
    # Charger et vérifier avant de réserver le moindre dossier de résultats.
    sorties = {}
    reseaux = {}
    if not creer_ae:
        sorties["autoencodeur"] = dossier_autoencodeur(jeu, ae["nom"], racine)
        reseaux["autoencodeur"] = charger_autoencodeur(
            jeu, ae["nom"], device, racine=racine
        )
        print(f"Autoencodeur chargé depuis {sorties['autoencodeur']} sur {device}")
    if not creer_dynamique:
        reseaux["dynamique"], meta = charger_dynamique(
            jeu, dynamique["nom"], device, racine=racine
        )
        if creer_ae:
            if not commun:
                _avertir_nouvel_ae(dynamique["nom"], meta["autoencodeur"])
        elif meta["autoencodeur"] != ae["nom"]:
            raise ValueError(f"Cette dynamique attend l'AE {meta['autoencodeur']}")
        sorties["dynamique"] = racine / jeu / "dynamiques" / dynamique["nom"]
        print(f"Dynamique chargée depuis {sorties['dynamique']} sur {device}")

    train = validation = evaluation = None
    if entrainement:
        dossier = dossier_entrainement(config, chemin)
        train = _partition(dossier, jeu, "entrainement")
        # Réservé à l'entraînement : une évaluation lit tout, dans l'ordre.
        train.episodes_melanges = reglage.get("episodes_melanges", 1)
        validation = _partition(dossier, jeu, "validation")
        for dataset in (train, validation):
            dataset.charger_en_memoire = reglage.get("charger_en_memoire", False)
        if test_final:
            evaluation = _partition(dossier, jeu, "test")
    elif split is not None:
        evaluation = _partition(dossier_dataset(config, chemin), jeu, split)
        for section in SECTIONS:
            taille = config[section]["batch_size"]
            if type(taille) is not int or (taille < 1 and taille != -1):
                raise ValueError(
                    f"{section}.batch_size doit être un entier positif ou -1"
                )
    donnees = train or evaluation
    if donnees is not None:
        for composant, sortie in sorties.items():
            _verifier_donnees(_meta(sortie), donnees, composant)

    world_model = None
    crees = {section for section in SECTIONS if config[section]["mode"] == "creation"}
    if entrainement:
        torch.manual_seed(reglage["graine"])
        if creer_ae:
            reseaux["autoencodeur"] = AutoencodeurConvolutif(
                train.forme_image, ae,
                longueur_historique=train.longueur_historique,
            ).to(device)
            if not creer_dynamique:
                # Refuser des dimensions incompatibles avant de créer un dossier.
                WorldModel(reseaux["autoencodeur"], reseaux["dynamique"])
            _, sorties["autoencodeur"] = demarrer_experience(
                chemin, nom=ae["nom"], sous_dossier=Path(jeu) / "autoencodeurs",
            )
            _archiver_contexte(
                sorties["autoencodeur"], train, reseaux["autoencodeur"], device,
                reglage["graine"], test_final,
            )
        elif min(gels[:2]) < 1:
            # Adapter une copie, l'AE chargé reste intact.
            origine = sorties["autoencodeur"]
            _, sorties["autoencodeur"] = demarrer_experience(
                chemin, nom=dynamique["nom"], sous_dossier=Path(jeu) / "autoencodeurs",
            )
            # Le rechargement lit l'architecture dans ce fichier.
            shutil.copy(origine / "pipeline.toml", sorties["autoencodeur"])
            _archiver_contexte(
                sorties["autoencodeur"], train, reseaux["autoencodeur"], device,
                reglage["graine"], test_final, autoencodeur_origine=origine.name,
                gels=gels._asdict(),
            )
            crees.add("autoencodeur")
        if commun:
            origine = sorties.get("dynamique")
            _, sorties["dynamique"] = demarrer_experience(
                chemin, nom=dynamique["nom"], sous_dossier=Path(jeu) / "dynamiques",
                racine_associee=racine / jeu / "world_models",
            )
            world_model = racine / jeu / "world_models" / sorties["dynamique"].name
            details = {}
            encodeur = reseaux["autoencodeur"]
            if creer_dynamique:
                # Même initialisation, que l'AE soit créé ou chargé.
                torch.manual_seed(reglage["graine"])
                reseaux["dynamique"] = MLP(
                    encodeur.dimension_latente, train.longueur_historique,
                    len(train.vocabulaire), encodeur.encodage, dynamique,
                ).to(device)
            else:
                # Le rechargement lit l'architecture dans pipeline.toml : reprendre
                # celle d'origine et garder à côté les réglages de cette reprise.
                sortie = sorties["dynamique"]
                (sortie / "pipeline.toml").replace(sortie / "pipeline-reprise.toml")
                shutil.copy(origine / "pipeline.toml", sortie)
                details["dynamique_origine"] = origine.name
                crees.add("dynamique")
            _archiver_contexte(
                sorties["dynamique"], train, reseaux["dynamique"], device,
                reglage["graine"], test_final,
                vocabulaire=train.vocabulaire, encodage=encodeur.encodage,
                dimension_latente=encodeur.dimension_latente,
                autoencodeur=sorties["autoencodeur"].name, gels=gels._asdict(),
                metrique_early_stopping=dynamique.get(
                    "metrique_early_stopping", "loss"
                ),
                **details,
            )
        else:
            world_model = dossier_nomme(
                racine / jeu / "world_models", sorties["autoencodeur"].name
            )

    modele = WorldModel(reseaux["autoencodeur"], reseaux["dynamique"])
    if entrainement:
        print(f"Dataset {train.dossier.name} | historique {train.longueur_historique}"
              f" | {device}")
        print(f"Entraînement {len(train)} | validation {len(validation)} transitions",
              flush=True)
        _entrainer(modele, train, validation, config, sorties, world_model, metrique)

    if evaluation is not None:
        nom_split = "test" if entrainement else split
        evaluateurs = {"autoencodeur": modele.autoencodeur, "dynamique": modele}
        for composant, evaluateur in evaluateurs.items():
            resultats = evaluateur.evaluer(
                evaluation, config[composant]["batch_size"], references=True
            )
            # Une évaluation de modèles chargés ne modifie pas leurs archives.
            if composant in crees:
                _ecrire_json(sorties[composant] / "test.json", resultats)
            print(f"--- {composant}")
            for nom, mesures in resultats.items():
                _afficher_mesures(f"{nom_split.capitalize()} {nom}", mesures)

    if creer_ae and not commun:
        # Le premier message est loin après un entraînement complet.
        _avertir_nouvel_ae(dynamique["nom"], meta["autoencodeur"])
    return Sorties(sorties["autoencodeur"], sorties["dynamique"], world_model)


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--config", type=Path, default=CONFIG_DEFAUT)
    partition = analyseur.add_mutually_exclusive_group()
    partition.add_argument("--test-final", action="store_true",
                           help="Tester les meilleurs poids une seule fois")
    partition.add_argument("--validation", action="store_true",
                           help="Évaluer des modèles chargés sur la validation")
    arguments = analyseur.parse_args()
    entrainer(arguments.config, test_final=arguments.test_final,
              validation_seule=arguments.validation)
