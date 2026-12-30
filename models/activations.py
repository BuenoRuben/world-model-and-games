"""Activations et dropout partagés entre les architectures."""

from inspect import signature

import torch
from torch import nn
from torch.nn.modules import activation as catalogue

# leaky_relu, LeakyReLU et leakyrelu désignent la même classe.
ACTIVATIONS = {nom.lower(): getattr(catalogue, nom) for nom in catalogue.__all__}
ACTIVATIONS["identity"] = nn.Identity


def _lire_valeur(texte: str) -> bool | int | float | str:
    """Convertir un paramètre écrit dans le TOML, ou le garder en texte."""
    if texte in ("true", "false"):
        return texte == "true"
    for convertir in (int, float):
        try:
            return convertir(texte)
        except ValueError:
            pass
    return texte


def creer_activation(description: str, contexte: str) -> nn.Module:
    """Créer une activation de PyTorch décrite par « nom:a:b » ou « nom:cle=a ».

    Les paramètres suivent l'ordre de PyTorch. Un court essai refuse avant
    l'entraînement un paramètre impossible ou une couche qui change les dimensions.
    """
    nom, *parametres = str(description).split(":")
    classe = ACTIVATIONS.get(nom.replace("_", "").lower())
    if classe is None:
        raise ValueError(f"{contexte} : activation inconnue {description!r}")
    try:
        # Sans cela, Identity ignorerait ses paramètres.
        if parametres and "*args" in str(signature(classe)):
            raise TypeError("cette activation n'a pas de paramètre")
        ordonnes, nommes = [], {}
        for parametre in parametres:
            cle, egal, valeur = parametre.rpartition("=")
            if egal:
                nommes[cle] = _lire_valeur(valeur)
            elif nommes:
                raise TypeError("placer les paramètres nommés à la fin")
            else:
                ordonnes.append(_lire_valeur(valeur))
        activation = classe(*ordonnes, **nommes).eval()
        # PReLU peut avoir un paramètre par canal.
        essai = torch.zeros(2, getattr(activation, "num_parameters", 2), 2, 2)
        if activation(essai).shape != essai.shape:
            raise ValueError("cette couche change les dimensions")
    except (AssertionError, RuntimeError, TypeError, ValueError) as erreur:
        raise ValueError(f"{contexte} : {description!r} refusée. {erreur}. Attendu : "
                         f"{classe.__name__}{signature(classe)}") from erreur
    return activation.train()


def lire_dropout(config: dict, nombre: int, contexte: str) -> list[float]:
    """Lire une probabilité par couche, toutes à 0 si la liste est absente."""
    dropout = config.get("dropout", [0] * nombre)
    if not isinstance(dropout, list) or len(dropout) != nombre:
        raise ValueError(f"{contexte}.dropout attend une liste de {nombre} valeurs")
    if any(type(p) not in (int, float) or not 0 <= p < 1 for p in dropout):
        raise ValueError(f"{contexte}.dropout : 0 <= p < 1 attendu")
    return dropout


def couches_dropout(p: float, module: type[nn.Module]) -> list[nn.Module]:
    """N'ajouter aucune couche à 0.

    Une couche de plus décalerait les noms des poids suivants et empêcherait de
    recharger les modèles déjà sauvegardés.
    """
    return [module(p)] if p else []
