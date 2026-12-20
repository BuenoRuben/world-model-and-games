"""Dessiner une observation binaire sans ouvrir de fenêtre."""

import torch

from .rules import Rules


def render_frame(
    rules: Rules,
    paddles: list[int],
    ball: tuple[int, int],
    scores: list[int],
) -> torch.Tensor:
    """Dessiner le score, les raquettes et la balle sur une nouvelle image."""
    image = torch.zeros((1, rules.height, rules.width), dtype=torch.uint8)
    for player, x in enumerate(rules.paddle_x):
        y = paddles[player]
        image[0, y:y + rules.paddle_height, x:x + rules.paddle_width] = 1
        for point in range(scores[player]):
            offset = 2 * point + 1
            column = offset if player == 0 else rules.width - 1 - offset
            image[0, 1:rules.score_height - 1, column] = 1

    x, y = ball
    image[0, y:y + rules.ball_size, x:x + rules.ball_size] = 1
    return image
