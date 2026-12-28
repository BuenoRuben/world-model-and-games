"""Cumuler les erreurs de prédiction communes à tous les modèles."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


class Mesures:
    """Cumuler les erreurs avant division par le nombre total de valeurs."""

    def __init__(self, device: torch.device):
        """Conserver les sommes sur le périphérique jusqu'à la fin du parcours."""
        self.sommes = torch.zeros(3, dtype=torch.float64, device=device)
        self.nombre = 0

    def ajouter(self, prediction: Tensor, cible: Tensor) -> None:
        """Calculer une MAE par canal et signaler la BCE hors domaine."""
        if prediction.shape != cible.shape:
            raise ValueError("Formes incompatibles entre prédiction et cible")
        erreur = prediction - cible
        # BCELoss refuse les valeurs hors [0, 1]. Un seul pixel invalide
        # rend la BCE indisponible pour toute la partition, sans altérer MAE et MSE.
        valide = (prediction >= 0) & (prediction <= 1)
        probabilites = torch.where(valide, prediction, 0.0)
        bce = F.binary_cross_entropy(probabilites, cible, reduction="sum")
        self.sommes[0] += bce.masked_fill(~valide.all(), float("nan"))
        self.sommes[1] += erreur.square().sum()
        self.sommes[2] += erreur.abs().sum()
        self.nombre += cible.numel()

    def moyennes(self) -> dict[str, float | None]:
        """Retourner les erreurs moyennes, y compris pour un dernier batch réduit."""
        if not self.nombre:
            raise ValueError("Impossible d'évaluer une partition vide")
        bce, mse, mae = (self.sommes / self.nombre).tolist()
        if not math.isfinite(mse) or not math.isfinite(mae):
            raise FloatingPointError("Prédiction non finie")
        return {"bce": None if math.isnan(bce) else bce, "mse": mse, "mae": mae}


def mesurer_reconstruction(prediction: Tensor, cible: Tensor) -> dict:
    """Mesurer une image ou une fenêtre avec les conventions de la validation."""
    mesures = Mesures(prediction.device)
    mesures.ajouter(prediction, cible)
    return mesures.moyennes()
