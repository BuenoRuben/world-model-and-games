"""Mesurer la reconstruction des historiques indépendamment de l'architecture."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from models.autoencoders import Auto_Encoder
from utils.dataset import DatasetEpisodes


class _Mesures:
    """Cumuler les erreurs avant division par le nombre total de valeurs."""

    def __init__(self, device: torch.device):
        """Conserver les sommes sur le périphérique jusqu'à la fin du parcours."""
        self.sommes = torch.zeros(3, dtype=torch.float64, device=device)
        self.nombre = 0

    def ajouter(self, prediction: Tensor, cible: Tensor) -> None:
        """Calculer une MAE par canal et signaler la BCE hors domaine."""
        if prediction.shape != cible.shape:
            raise ValueError("Formes incompatibles entre reconstruction et historique")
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
            raise FloatingPointError("Reconstruction non finie")
        return {"bce": None if math.isnan(bce) else bce, "mse": mse, "mae": mae}


def mesurer_reconstruction(prediction: Tensor, cible: Tensor) -> dict:
    """Mesurer une image ou une fenêtre avec les conventions de la validation."""
    mesures = _Mesures(prediction.device)
    mesures.ajouter(prediction, cible)
    return mesures.moyennes()


@torch.inference_mode()
def evaluer_autoencodeur(
    modele: Auto_Encoder, dataset: DatasetEpisodes, batch_size: int,
    *, references: bool = False,
) -> dict[str, dict[str, float | None]]:
    """Comparer le modèle, l'écran noir et la copie sur les mêmes historiques."""
    device = next(modele.parameters()).device
    noms = ("modele", "noir", "copie") if references else ("modele",)
    mesures = {nom: _Mesures(device) for nom in noms}
    entrainement = modele.training
    modele.eval()
    try:
        for batch in dataset.batchs_historiques(batch_size):
            cible = batch.to(device)
            mesures["modele"].ajouter(modele(cible), cible)
            if references:
                mesures["noir"].ajouter(torch.zeros_like(cible), cible)
                mesures["copie"].ajouter(cible, cible)
    finally:
        modele.train(entrainement)
    return {nom: mesure.moyennes() for nom, mesure in mesures.items()}
