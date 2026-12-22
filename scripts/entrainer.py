"""Entraîner puis évaluer un autoencodeur sur un dataset préparé."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import torch

from models.autoencoders import AutoencodeurConvolutif
from utils.config import CONFIG_DEFAUT, dossier_entrainement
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


def entrainer(chemin: Path = CONFIG_DEFAUT, *, test_final: bool = False) -> Path:
    """Lancer l'AE et réserver le test à une demande explicite en fin de parcours."""
    config, sortie = demarrer_experience(chemin)
    dossier = dossier_entrainement(config, chemin)
    jeu = config["experience"]["jeu"]
    train = _partition(dossier, jeu, "entrainement")
    validation = _partition(dossier, jeu, "validation")
    test = _partition(dossier, jeu, "test") if test_final else None
    reglage = config["entrainement"]
    ae = config["autoencodeur"]
    device = choisir_device(reglage["device"])
    torch.manual_seed(reglage["graine"])
    modele = AutoencodeurConvolutif(train.forme_image, ae).to(device)
    total = math.ceil(len(train) / ae["batch_size"])
    epochs = ae["epochs"]
    print(f"Dataset {dossier.name} | historique {train.longueur_historique} | {device}")
    print(f"Entraînement {len(train)} | validation {len(validation)} transitions")
    print(f"AE {ae['architecture']} {ae['encodage']} | latent {ae['dimension_latente']}"
          f" | {ae['optimizer']} | {ae['loss']} | lr {ae['learning_rate']}"
          f" | batch {ae['batch_size']} | {epochs} époques")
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
        if epoch == 0:
            _afficher_mesures("Noir", bilan["noir"])
            _afficher_mesures("Copie", bilan["copie"])
        print(f"Époque {epoch}/{epochs} | {bilan['secondes']:.1f} s | "
              f"train loss {_valeur(bilan['train_loss'])}")
        _afficher_mesures("Validation", bilan["modele"])
        epoch += 1
        debut = dernier = perf_counter()

    if test is not None:
        for nom, mesures in evaluer_autoencodeur(
            modele, test, ae["batch_size"], references=True
        ).items():
            _afficher_mesures(f"Test {nom}", mesures)

    print("=" * 72)
    print("ATTENTION : entraînement du modèle de dynamique non implémenté (#6).")
    print("=" * 72)
    return sortie


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--config", type=Path, default=CONFIG_DEFAUT)
    analyseur.add_argument("--test-final", action="store_true",
                           help="Évaluer les derniers poids sur le test une seule fois")
    arguments = analyseur.parse_args()
    entrainer(arguments.config, test_final=arguments.test_final)
