"""Une archive ZIP par échange, sans dépendance au simulateur."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .sequence import Sequence


def save_recording(path: str | Path, sequence: Sequence) -> None:
    """Créer une archive versionnée sans écraser un échange existant."""
    metadata = {
        "version": 1,
        "width": sequence.width,
        "height": sequence.height,
        "channels": sequence.channels,
        "actions": sequence.actions,
    }
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        archive.writestr("sequence.json", json.dumps(metadata))
        archive.writestr("frames.bin", b"".join(sequence.frames))


def load_recording(path: str | Path) -> Sequence:
    """Lire les octets et les commandes en vérifiant le format et la taille."""
    with ZipFile(path) as archive:
        info = json.loads(archive.read("sequence.json"))
        if info["version"] != 1:
            raise ValueError("Version de séquence inconnue")
        width, height, channels = (info[k] for k in ("width", "height", "channels"))
        if any(type(n) is not int or n < 1 for n in (width, height, channels)):
            raise ValueError("Dimensions invalides")
        size = width * height * channels
        actions = info["actions"]
        if not isinstance(actions, list) or any(type(a) is not list for a in actions):
            raise ValueError("Commandes invalides")
        if archive.getinfo("frames.bin").file_size != size * (len(actions) + 1):
            raise ValueError("Taille des images incohérente")
        with archive.open("frames.bin") as stream:
            frames = tuple(stream.read(size) for _ in range(len(actions) + 1))
    return Sequence(width, height, frames, tuple(map(tuple, actions)), channels)
