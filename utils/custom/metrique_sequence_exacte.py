"""Juger un modèle à mémoire sur des parties entières."""

import torch

from utils.simulation import arrondir_pixels


def sequence_exacte(modele, dataset, reglages: dict) -> float:
    """Renvoyer la part d'images entièrement justes, entre 0 et 1.

    Le modèle ne reçoit que les touches : prédire une partie revient à la simuler.
    L'image de départ, toujours la même, n'est pas comptée. Un seul pixel faux rend
    l'image fausse.
    """
    device = next(modele.parameters()).device
    pixels = dataset.pixel_min, dataset.pixel_max
    justes = torch.zeros((), dtype=torch.long, device=device)
    nombre = 0
    for commandes, images in dataset.batchs_parties(reglages["batch_size"]):
        prediction = arrondir_pixels(modele(commandes.to(device)), *pixels)[:, 1:]
        reelles = arrondir_pixels(images.to(device), *pixels)[:, 1:]
        exactes = (prediction == reelles).flatten(2).all(2)
        justes += exactes.sum()
        nombre += exactes.numel()
    return justes.item() / nombre
