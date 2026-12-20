"""Lire des échanges sans initialiser de jeu."""

import json
from zipfile import ZipFile

import pytest

from utils.recording import load_recording, save_recording
from utils.sequence import Sequence


def test_round_trip(tmp_path):
    path = tmp_path / "demo.zip"
    sequence = Sequence(1, 1, (b"abc", b"xyz"), (("left",),), channels=3)
    save_recording(path, sequence)
    assert load_recording(path) == sequence
    with pytest.raises(FileExistsError):
        save_recording(path, sequence)


@pytest.mark.parametrize("version, data", [(2, b"ab"), (1, b"a")])
def test_invalid_recording(tmp_path, version, data):
    path = tmp_path / "invalid.zip"
    info = dict(version=version, width=2, height=1, channels=1, actions=[])
    with ZipFile(path, "w") as archive:
        archive.writestr("sequence.json", json.dumps(info))
        archive.writestr("frames.bin", data)
    with pytest.raises(ValueError):
        load_recording(path)
