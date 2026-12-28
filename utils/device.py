"""Choisir le périphérique de calcul."""

import torch


def choisir_device(nom: str) -> torch.device:
    """Privilégier CUDA en mode automatique et respecter le choix explicite."""
    if nom == "auto":
        nom = "cuda" if torch.cuda.is_available() else "cpu"
    if nom == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible. Vérifier PyTorch ou choisir device=cpu.")
    return torch.device(nom)
