"""Entraîner un autoencodeur sur les historiques, sans commandes ni images futures."""

import math
from collections.abc import Callable, Iterator
from time import perf_counter

import numpy as np
import torch
from torch import nn

from models.autoencoders import Auto_Encoder
from utils.dataset import DatasetEpisodes
from utils.evaluer_autoencodeur import evaluer_autoencodeur


def choisir_device(nom: str) -> torch.device:
    """Privilégier CUDA en mode automatique et respecter le choix explicite."""
    if nom == "auto":
        nom = "cuda" if torch.cuda.is_available() else "cpu"
    if nom == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible. Vérifier PyTorch ou choisir device=cpu.")
    return torch.device(nom)


def _entrainer_epoque(
    modele: Auto_Encoder, dataset: DatasetEpisodes, batch_size: int,
    optimizer: torch.optim.Optimizer, critere: nn.Module, rng: np.random.Generator,
    progression: Callable[[int], None] | None,
) -> float:
    """Mettre à jour les poids et pondérer la loss par le nombre de pixels traités."""
    modele.train()
    device = next(modele.parameters()).device
    somme = torch.zeros((), device=device, dtype=torch.float64)
    nombre = 0
    for numero, batch in enumerate(dataset.batchs_historiques(batch_size, rng), 1):
        historique = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = critere(modele(historique), historique)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss non finie au batch {numero}")
        loss.backward()
        optimizer.step()
        somme += loss.detach() * historique.numel()
        nombre += historique.numel()
        if progression is not None:
            progression(numero)
    if not nombre:
        raise ValueError("La partition d'entraînement est vide")
    return somme.item() / nombre


def entrainer_autoencodeur(
    modele: Auto_Encoder, entrainement: DatasetEpisodes, validation: DatasetEpisodes,
    config: dict, progression: Callable[[int], None] | None = None,
) -> Iterator[dict]:
    """Produire un bilan initial puis un bilan par époque, sans consulter le test."""
    ae = config["autoencodeur"]
    batch_size = ae["batch_size"]
    rng = np.random.default_rng(config["entrainement"]["graine"])
    criteres = {"binary_cross_entropy": nn.BCELoss, "mse": nn.MSELoss}
    optimiseurs = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW,
                   "sgd": torch.optim.SGD}
    critere = criteres[config["entrainement"]["loss"]]()
    optimizer = optimiseurs[ae["optimizer"]](
        modele.parameters(), lr=ae["learning_rate"]
    )

    bce = config["entrainement"]["loss"] == "binary_cross_entropy"
    metrique = "bce" if bce else "mse"
    meilleur = math.inf
    meilleure_epoque = 0
    for epoch in range(ae["epochs"] + 1):
        debut = perf_counter()
        loss = None
        if epoch:
            loss = _entrainer_epoque(
                modele, entrainement, batch_size, optimizer, critere, rng, progression
            )
        mesures = evaluer_autoencodeur(
            modele, validation, batch_size, references=epoch == 0
        )
        # Le bilan initial décrit les poids aléatoires, jamais candidats.
        if epoch:
            score = mesures["modele"][metrique]
            if score is None or not math.isfinite(score):
                raise FloatingPointError(f"Validation {metrique} indisponible")
            if score < meilleur:
                meilleur, meilleure_epoque = score, epoch
        yield {
            "meilleure_epoque": meilleure_epoque,
            "meilleure_validation": meilleur if epoch else None,
            "epoch": epoch,
            "train_loss": loss,
            "secondes": perf_counter() - debut,
            **mesures,
        }
        if epoch - meilleure_epoque >= ae["patience"]:
            break
