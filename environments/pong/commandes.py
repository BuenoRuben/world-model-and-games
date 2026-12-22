"""Traduction des touches pour le simulateur et pour le modèle."""

import torch

ORDRE_TOUCHES = ("z", "s", "up", "down")


def encoder_touches(touches: list[str]) -> torch.Tensor:
    """Conserver les quatre touches, y compris les directions opposées."""
    return torch.tensor(
        [touche in touches for touche in ORDRE_TOUCHES], dtype=torch.bool
    )


def deplacer_raquettes(
    raquettes: list[int], touches: list[str], limite_haute: int, limite_basse: int
) -> None:
    """Avancer chaque raquette d'un pixel, dans les limites du terrain."""
    for joueur, (haut, bas) in enumerate((ORDRE_TOUCHES[:2], ORDRE_TOUCHES[2:])):
        delta = int(bas in touches) - int(haut in touches)
        raquettes[joueur] = max(
            limite_haute, min(limite_basse, raquettes[joueur] + delta)
        )
