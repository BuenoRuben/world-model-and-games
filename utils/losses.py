"""Lire la section [losses] et calculer les losses de l'entraînement."""

import math
from collections.abc import Callable
from typing import NamedTuple

from torch import Tensor, nn

from utils.custom import charger_fonction

PIXELS = {"binary_cross_entropy": nn.BCELoss, "mse": nn.MSELoss}


def mse_normalisee(predit: Tensor, cible: Tensor) -> Tensor:
    """Compter les écarts en variances de chaque coordonnée de la cible.

    Avec une MSE simple, rétrécir les latents réduirait la loss sans améliorer la
    prédiction. Le gradient traverse la variance, pour que l'AE le voie aussi.
    Un seul exemple n'a pas de variance et ne compte pas.
    """
    if len(cible) < 2:
        return (predit - cible) * 0
    variance = cible.var(dim=0, correction=0)
    return (predit - cible).square() / (variance + 1e-8)


def mse_normalisee_commune(predit: Tensor, cible: Tensor) -> Tensor:
    """Compter les écarts avec une seule variance, la moyenne de celles des coordonnées.

    Contrairement à `mse_normalisee`, tourner les latents ne change pas la loss.
    """
    if len(cible) < 2:
        return (predit - cible) * 0
    variance = cible.var(dim=0, correction=0).mean()
    return (predit - cible).square() / (variance + 1e-8)


def ecarts_quadratiques(predit: Tensor, cible: Tensor) -> Tensor:
    """Compter les écarts sans tenir compte de l'échelle des latents."""
    return (predit - cible).square()


# Un écart par valeur, sans moyenne : chaque pas est pesé ensuite.
LATENTS = {
    "mse_normalisee_commune": mse_normalisee_commune,
    "mse_normalisee": mse_normalisee,
    "mse": ecarts_quadratiques,
}


class Losses(NamedTuple):
    """Fonctions choisies et coefficients placés devant chaque loss."""

    prediction: str
    lambda_prediction: float
    reconstruction: str
    lambda_reconstruction: float
    consistency: Callable[[Tensor, Tensor], Tensor]
    lambda_consistency: float
    fenetre_prediction: bool


def lire_loss_sequence(config: dict) -> str:
    """Lire la seule loss d'un modèle à mémoire, qui n'a ni AE ni latent à comparer."""
    fonction = config.get("losses", {}).get("prediction", {}).get("fonction")
    if fonction not in PIXELS:
        raise ValueError("losses.prediction.fonction doit être binary_cross_entropy "
                         "ou mse")
    return fonction


def lire_losses(config: dict) -> Losses:
    """Vérifier [losses] et compléter les réglages absents.

    `entrainement.loss`, utilisé avant cette section, sert de fonction par défaut
    pour les deux losses de pixels.
    """
    sections = config.get("losses", {})
    inconnues = set(sections) - {"prediction", "reconstruction", "consistency"}
    if inconnues:
        raise ValueError(f"losses inconnues : {', '.join(sorted(inconnues))}")
    ancienne = config.get("entrainement", {}).get("loss")
    valeurs = []
    for nom, coefficient, defaut in (
        ("prediction", 1, ancienne), ("reconstruction", 1, ancienne),
        ("consistency", 0, "mse_normalisee_commune"),
    ):
        section = sections.get(nom, {})
        fonction = section.get("fonction", defaut)
        if nom == "consistency":
            fonction = LATENTS.get(fonction) or charger_fonction(fonction)
        elif fonction not in PIXELS:
            raise ValueError(
                f"losses.{nom}.fonction (ou entrainement.loss) doit être "
                "binary_cross_entropy ou mse"
            )
        coefficient = section.get("lambda", coefficient)
        if (type(coefficient) not in (int, float) or not math.isfinite(coefficient)
                or coefficient < 0):
            raise ValueError(f"losses.{nom}.lambda doit être fini, positif ou nul")
        valeurs += [fonction, coefficient]
    fenetre = sections.get("prediction", {}).get("fenetre", False)
    if type(fenetre) is not bool:
        raise ValueError("losses.prediction.fenetre doit être true ou false")
    losses = Losses(*valeurs, fenetre)
    if not losses.lambda_prediction and not losses.lambda_consistency:
        raise ValueError("losses : la dynamique a besoin d'un lambda non nul pour "
                         "prediction ou consistency")
    return losses
