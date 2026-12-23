"""Conserver les paramètres de chaque expérience."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

from .config import CONFIG_DEFAUT, analyser_config


def _git_commit() -> str | None:
    """Lire le commit courant du projet sans le modifier, ou renvoyer None."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=CONFIG_DEFAUT.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def verifier_nom(nom: str) -> None:
    """Limiter la création et la lecture à un enfant direct du dossier choisi."""
    if (not isinstance(nom, str) or not nom or Path(nom).name != nom
            or nom in (".", "..") or ":" in nom or "\\" in nom):
        raise ValueError("Le nom doit être un nom de dossier simple")


def dossier_nomme(racine: Path, nom: str = "_defaut",
                  racine_associee: Path | None = None) -> Path:
    """Réserver un nom libre, éventuellement dans les deux dossiers associés."""
    if nom == "_defaut":
        nom = datetime.now().strftime("%Y%m%d_%H%M")
    verifier_nom(nom)
    racine.mkdir(parents=True, exist_ok=True)
    if racine_associee is not None:
        racine_associee.mkdir(parents=True, exist_ok=True)
    numero = 0
    while True:
        candidat = nom if numero == 0 else f"{nom}-{numero}"
        dossier = racine / candidat
        try:
            dossier.mkdir()
        except FileExistsError:
            numero += 1
            continue
        if racine_associee is not None:
            try:
                (racine_associee / candidat).mkdir()
            except FileExistsError:
                dossier.rmdir()
                numero += 1
                continue
        return dossier


def demarrer_experience(chemin: str | Path = CONFIG_DEFAUT, *,
                        nom: str | None = None,
                        sous_dossier: Path = Path(),
                        racine_associee: Path | None = None) -> tuple[dict, Path]:
    """Archiver la configuration et renvoyer les paramètres et le dossier créés."""
    chemin = Path(chemin).resolve()
    contenu = chemin.read_bytes()
    config = analyser_config(contenu)
    experience = config["experience"]
    maintenant = datetime.now(timezone.utc)
    metadonnees = {
        "debut_utc": maintenant.isoformat(),
        "graine": experience["graine"],
        "commit_git": _git_commit(),
    }

    racine = chemin.parent / experience["dossier_resultats"] / sous_dossier
    racine.mkdir(parents=True, exist_ok=True)
    if nom is None:
        dossier = Path(mkdtemp(
            prefix=maintenant.strftime("%Y%m%d_%H%M%SZ_"), dir=racine
        ))
    else:
        dossier = dossier_nomme(racine, nom, racine_associee)
    (dossier / "pipeline.toml").write_bytes(contenu)
    (dossier / "metadonnees.json").write_text(
        json.dumps(metadonnees, indent=2) + "\n", encoding="utf-8"
    )
    return config, dossier
