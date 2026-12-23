"""Conserver un seul jeu de poids par expérience nommée."""

import json
from pathlib import Path

import torch
from torch import nn


def sauvegarder_poids(modele: nn.Module, dossier: Path, bilan: dict) -> None:
    """Remplacer les poids après écriture complète et tracer le score retenu."""
    temporaire = dossier / "poids.pt.tmp"
    torch.save(modele.state_dict(), temporaire)
    temporaire.replace(dossier / "poids.pt")
    chemin = dossier / "metadonnees.json"
    meta = json.loads(chemin.read_text(encoding="utf-8"))
    meta.update(meilleure_epoque=bilan["epoch"],
                meilleure_validation=bilan["meilleure_validation"])
    chemin.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def restaurer_poids(modele: nn.Module, dossier: Path) -> None:
    """Restaurer strictement les paramètres et buffers sur le device du modèle."""
    poids = torch.load(dossier / "poids.pt", map_location="cpu", weights_only=True)
    modele.load_state_dict(poids)
