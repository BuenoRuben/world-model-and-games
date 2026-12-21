"""Contrôler le fichier et la visionneuse sans simulateur installé pour ce jeu."""

import numpy as np
import pytest

from utils.recording import Recording, load


@pytest.fixture
def match():
    """Trois images distinctes et deux commandes, dont une sans touche."""
    frames = np.array([[[[0, 0]]], [[[0, 1]]], [[[1, 0]]]], dtype=np.uint8)
    return Recording("demo", {}, 17, [["z", "x"], []], frames)


def test_round_trip(tmp_path, match):
    """Retrouver les pixels, le type et toutes les touches après compression."""
    restored = load(match.save(tmp_path))
    np.testing.assert_array_equal(restored.frames, match.frames, strict=True)
    assert restored.actions == [["z", "x"], []]
    assert restored.seed == 17


def test_missing_frame(match):
    """Refuser deux images pour deux commandes dès la création."""
    with pytest.raises(ValueError, match="T [+] 1"):
        Recording("demo", {}, 17, match.actions, match.frames[:2])
