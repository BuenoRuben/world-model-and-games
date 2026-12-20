"""Vérifier le rendu Tk sous écran virtuel sans interaction manuelle."""

import os
from unittest.mock import patch

import pytest

from environments.pong.play import play


@pytest.mark.skipif(os.getenv("TEST_DISPLAY") != "1", reason="Écran virtuel requis")
def test_display():
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    config = {
        "experiment": {"seed": 42},
        "games": {"pong": {"width": 64, "height": 48, "scale": 10, "fps": 24}},
    }

    def check_frame():
        """Contrôler la taille, le fond et la raquette gauche à l'écran."""
        image = root.winfo_children()[1].image
        assert (image.width(), image.height()) == (640, 480)
        assert image.get(0, 0) == (0, 0, 0)
        assert image.get(10, 200) == (255, 255, 255)

    try:
        with patch.object(tk, "Tk", return_value=root):
            with patch.object(root, "mainloop", check_frame):
                play(config)
    finally:
        root.destroy()
