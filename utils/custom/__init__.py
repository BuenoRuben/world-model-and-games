"""Fonctions personnalisées, désignées par leur chemin dans le TOML."""

from collections.abc import Callable
from importlib import import_module


def charger_fonction(chemin: str) -> Callable:
    """Importer « paquet.module.fonction » et citer le chemin s'il est faux."""
    module, _, nom = chemin.rpartition(".") if isinstance(chemin, str) else ("", "", "")
    if not module:
        raise ValueError(f"Chemin attendu, comme paquet.module.fonction : {chemin!r}")
    try:
        fonction = getattr(import_module(module), nom)
    except (ImportError, AttributeError) as erreur:
        raise ValueError(f"Fonction introuvable : {chemin} ({erreur})") from erreur
    if not callable(fonction):
        raise ValueError(f"{chemin} n'est pas une fonction")
    return fonction
