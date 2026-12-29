"""Peser les pas d'une séquence dans la loss."""

import math
from collections.abc import Callable, Iterable

import torch
from torch import Tensor

from utils.custom import charger_fonction


def uniforme(nombre: int) -> list[int]:
    """Donner la même importance à tous les pas."""
    return [1] * nombre


def lire_ponderation(reglages: dict) -> Callable[[int], Iterable[float]]:
    """Lire `poids_pas`, « uniforme » ou le chemin d'une fonction du nombre de pas."""
    chemin = reglages.get("poids_pas", "uniforme")
    return uniforme if chemin == "uniforme" else charger_fonction(chemin)


def calculer_poids(ponderation: Callable, nombre: int) -> Tensor:
    """Ramener à une somme de 1 les poids choisis pour `nombre` pas."""
    try:
        poids = [float(valeur) for valeur in ponderation(nombre)]
    except TypeError as erreur:
        raise ValueError(f"poids_pas doit renvoyer des nombres : {erreur}") from erreur
    if len(poids) != nombre:
        raise ValueError(f"poids_pas : {nombre} poids attendus, {len(poids)} reçus")
    if not all(math.isfinite(valeur) and valeur >= 0 for valeur in poids):
        raise ValueError(f"poids_pas : nombres finis positifs attendus, {poids}")
    if not sum(poids):
        raise ValueError("poids_pas : au moins un poids doit être positif")
    return torch.tensor(poids) / sum(poids)
