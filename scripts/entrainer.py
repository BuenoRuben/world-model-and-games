"""Entraîner puis évaluer un autoencodeur sur un dataset préparé."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from models.autoencoders import AutoencodeurConvolutif, charger_autoencodeur
from models.autoencoders.chargement import dossier_autoencodeur
from models.sauvegarde import restaurer_poids, sauvegarder_poids
from utils.config import (
    CONFIG_DEFAUT, charger_config, dossier_dataset, dossier_entrainement,
)
from utils.dataset import DatasetEpisodes
from utils.entrainer_autoencodeur import choisir_device, entrainer_autoencodeur
from utils.evaluer_autoencodeur import evaluer_autoencodeur
from utils.experience import demarrer_experience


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
    """Présenter les trois métriques d'une reconstruction sur une partition."""
    valeurs = " | ".join(f"{k.upper()} {_valeur(v)}" for k, v in mesures.items())
    print(f"{nom} | {valeurs}", flush=True)


def _archiver_contexte(sortie: Path, train: DatasetEpisodes, modele: torch.nn.Module,
                       device: torch.device, graine: int, test_final: bool) -> None:
    """Compléter la trace de l'expérience avec les paramètres réellement utilisés."""
    chemin = sortie / "metadonnees.json"
    contexte = json.loads(chemin.read_text(encoding="utf-8"))
    contexte.update(
        version_modele=1, jeu=train.jeu, pixel_min=train.pixel_min,
        pixel_max=train.pixel_max,
        dataset=train.dossier.name, collecte=train.collecte.resolve().name,
        longueur_historique=train.longueur_historique, forme_image=train.forme_image,
        graine_entrainement=graine, device=str(device), torch=torch.__version__,
        parametres=sum(p.numel() for p in modele.parameters() if p.requires_grad),
        test_final=test_final,
    )
    chemin.write_text(json.dumps(contexte, indent=2) + "\n", encoding="utf-8")


def _ecrire_bilan(sortie: Path, bilan: dict) -> None:
    """Écrire une ligne par époque sans perdre les précédentes en cas d'arrêt."""
    chemin = sortie / "metriques.csv"
    with chemin.open("a", encoding="utf-8", newline="") as fichier:
        csv_sortie = csv.writer(fichier)
        if bilan["epoch"] == 0:
            csv_sortie.writerow(["epoch", "train_loss", "val_bce", "val_mse",
                                 "val_mae", "secondes"])
        mesures = bilan["modele"]
        csv_sortie.writerow([bilan["epoch"], bilan["train_loss"], mesures["bce"],
                             mesures["mse"], mesures["mae"], bilan["secondes"]])


def _charger(config: dict, chemin: Path, split: str | None) -> Path:
    """Charger sans créer de dossier et évaluer uniquement sur demande."""
    exp = config["experience"]
    jeu = exp["jeu"]
    racine = chemin.resolve().parent / exp["dossier_resultats"]
    ae = config["autoencodeur"]
    dossier = dossier_autoencodeur(jeu, ae["nom"], racine)
    device = choisir_device(config["entrainement"]["device"])
    modele = charger_autoencodeur(jeu, ae["nom"], device, racine=racine)
    print(f"Autoencodeur chargé depuis {dossier} sur {device}")
    if split is not None:
        taille = ae["batch_size"]
        if type(taille) is not int or taille < 1:
            raise ValueError("autoencodeur.batch_size doit être un entier positif")
        donnees = _partition(dossier_dataset(config, chemin), jeu, split)
        meta = json.loads((dossier / "metadonnees.json").read_text(encoding="utf-8"))
        if (donnees.forme_image != tuple(meta["forme_image"])
                or donnees.longueur_historique != meta["longueur_historique"]
                or donnees.pixel_min != meta["pixel_min"]
                or donnees.pixel_max != meta["pixel_max"]):
            raise ValueError("Dataset incompatible avec les dimensions ou les pixels")
        scores = evaluer_autoencodeur(modele, donnees, taille, references=True)
        for nom, mesures in scores.items():
            _afficher_mesures(f"{split} {nom}", mesures)
    return dossier


def entrainer(chemin: Path = CONFIG_DEFAUT, *, test_final: bool = False,
              validation_seule: bool = False) -> Path:
    """Lancer l'AE et réserver le test à une demande explicite en fin de parcours."""
    config = charger_config(chemin)
    ae = config["autoencodeur"]
    if test_final and validation_seule:
        raise ValueError("Choisir une seule partition à évaluer")
    if ae["mode"] == "chargement":
        split = "validation" if validation_seule else "test" if test_final else None
        return _charger(config, chemin, split)
    if ae["mode"] != "creation":
        raise ValueError("autoencodeur.mode doit être creation ou chargement")
    if validation_seule:
        raise ValueError("--validation exige le mode chargement")
    dossier = dossier_entrainement(config, chemin)
    jeu = config["experience"]["jeu"]
    train = _partition(dossier, jeu, "entrainement")
    validation = _partition(dossier, jeu, "validation")
    test = _partition(dossier, jeu, "test") if test_final else None
    reglage = config["entrainement"]
    _, sortie = demarrer_experience(
        chemin, nom=ae["nom"], sous_dossier=Path(jeu) / "autoencodeurs",
    )
    device = choisir_device(reglage["device"])
    torch.manual_seed(reglage["graine"])
    modele = AutoencodeurConvolutif(
        train.forme_image, ae, longueur_historique=train.longueur_historique,
    ).to(device)
    _archiver_contexte(sortie, train, modele, device, reglage["graine"], test_final)
    total = math.ceil(len(train) / ae["batch_size"])
    epochs = ae["epochs"]
    print(f"Dataset {dossier.name} | historique {train.longueur_historique} | {device}")
    print(f"Entraînement {len(train)} | validation {len(validation)} transitions")
    print(f"AE {ae['architecture']} {ae['encodage']} | latent {ae['dimension_latente']}"
          f" | {ae['optimizer']} | {reglage['loss']} | lr {ae['learning_rate']}"
          f" | batch {ae['batch_size']} | epochs {epochs}")
    print(f"Résultats dans {sortie}", flush=True)

    def progression(numero: int) -> None:
        """Estimer le temps restant de l'époque à partir des batchs terminés."""
        nonlocal dernier
        maintenant = perf_counter()
        if maintenant - dernier >= 2 or numero == total:
            restant = (maintenant - debut) * (total - numero) / numero
            print(f"Époque {epoch}/{epochs} | batch {numero}/{total} | "
                  f"reste environ {restant:.0f} s avant validation", flush=True)
            dernier = maintenant

    epoch = 0
    debut = dernier = perf_counter()
    for bilan in entrainer_autoencodeur(modele, train, validation, config, progression):
        epoch = bilan["epoch"]
        _ecrire_bilan(sortie, bilan)
        if epoch and epoch == bilan["meilleure_epoque"]:
            sauvegarder_poids(modele, sortie, bilan)
        if epoch == 0:
            references = {nom: bilan[nom] for nom in ("noir", "copie")}
            (sortie / "references_validation.json").write_text(
                json.dumps(references, indent=2) + "\n", encoding="utf-8"
            )
            _afficher_mesures("Noir", bilan["noir"])
            _afficher_mesures("Copie", bilan["copie"])
        print(f"Époque {epoch}/{epochs} | {bilan['secondes']:.1f} s | "
              f"train loss {_valeur(bilan['train_loss'])}")
        _afficher_mesures("Validation", bilan["modele"])
        epoch += 1
        debut = dernier = perf_counter()

    if epoch - 1 < epochs:
        print(f"Arrêt anticipé après {epoch - 1} époques")
    print(f"Meilleurs poids à l'époque {bilan['meilleure_epoque']}")
    if test is not None:
        restaurer_poids(modele, sortie)
        resultats = evaluer_autoencodeur(
            modele, test, ae["batch_size"], references=True
        )
        (sortie / "test.json").write_text(
            json.dumps(resultats, indent=2) + "\n", encoding="utf-8"
        )
        for nom, mesures in resultats.items():
            _afficher_mesures(f"Test {nom}", mesures)

    print("=" * 72)
    print("ATTENTION : entraînement du modèle de dynamique non implémenté (#6).")
    print("=" * 72)
    return sortie


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--config", type=Path, default=CONFIG_DEFAUT)
    partition = analyseur.add_mutually_exclusive_group()
    partition.add_argument("--test-final", action="store_true",
                           help="Tester les meilleurs poids une seule fois")
    partition.add_argument("--validation", action="store_true",
                           help="Évaluer un AE chargé sur la validation")
    arguments = analyseur.parse_args()
    entrainer(arguments.config, test_final=arguments.test_final,
              validation_seule=arguments.validation)
