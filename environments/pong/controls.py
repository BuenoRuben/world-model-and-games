"""Traduction des touches pour le simulateur et pour le modèle."""

import torch

KEY_ORDER = ("z", "s", "up", "down")


def encode_keys(keys: list[str]) -> torch.Tensor:
    """Conserver les quatre touches, y compris les directions opposées."""
    return torch.tensor([key in keys for key in KEY_ORDER], dtype=torch.bool)


def move_paddles(
    paddles: list[int], keys: list[str], top: int, bottom: int
) -> None:
    """Avancer chaque raquette d'un pixel, dans les limites du terrain."""
    for player, (up, down) in enumerate((KEY_ORDER[:2], KEY_ORDER[2:])):
        delta = int(down in keys) - int(up in keys)
        paddles[player] = max(top, min(bottom, paddles[player] + delta))
