"""Importance de chaque pas quand l'entraînement enchaîne plusieurs prédictions."""


def croissant(nombre: int) -> range:
    """Donner 1, 2, 3, etc. : tenir longtemps compte plus que bien commencer."""
    return range(1, nombre + 1)


def decroissant(nombre: int) -> range:
    """Donner par exemple 3, 2, 1 : bien commencer compte plus."""
    return range(nombre, 0, -1)
