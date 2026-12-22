"""Exécuter les mêmes vérifications de collecte pour chaque environnement."""

import json
import tomllib
from collections import Counter
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.collecter import collecter
from utils.collecte import collecter_episodes
from utils.config import jeux_disponibles
from utils.enregistrement import charger

JEUX = jeux_disponibles()


@pytest.fixture(params=JEUX)
def collecter_jeu(request, tmp_path):
    """Utiliser les paramètres de référence du jeu et isoler les sorties."""
    nom = request.param
    chemin = Path(__file__).parent / nom / "config.toml"
    with chemin.open("rb") as fichier:
        config = tomllib.load(fichier)
    config["experience"].update(jeu=nom, graine=42, dossier_donnees=str(tmp_path))
    controleur = import_module(f"environnements.{nom}.controleur")

    def lancement(dossier, nombre=1, sauvegarder_images=True):
        """Charger les épisodes produits dans un dossier réservé au lancement."""
        config["collecte"] = {"episodes": nombre}
        config["enregistrement"] = {"sauvegarder_images": sauvegarder_images}
        dossier = tmp_path / dossier
        lignes = list(collecter_episodes(config, dossier, controleur.Parametres()))
        assert len(lignes) == nombre
        return [charger(dossier / ligne["fichier"]) for ligne in lignes]

    return lancement


if JEUX:
    def test_collecte_reproductible(collecter_jeu):
        """Reproduire les graines, commandes et pixels des trois épisodes."""
        premier = collecter_jeu("first", nombre=3)
        deuxieme = collecter_jeu("second", nombre=3)
        for original, copie in zip(premier, deuxieme, strict=True):
            assert original.graine == copie.graine
            assert original.commandes == copie.commandes
            np.testing.assert_array_equal(original.images, copie.images, strict=True)

    def test_collecte_sans_images(collecter_jeu):
        """Retrouver toutes les images du même épisode depuis ses commandes."""
        original, = collecter_jeu("full")
        compact, = collecter_jeu("compact", sauvegarder_images=False)
        assert compact.images is None
        assert original.commandes == compact.commandes
        np.testing.assert_array_equal(compact.rendre(), original.images, strict=True)

    def test_collecte_sans_fenetre(collecter_jeu):
        """Collecter un épisode sans autoriser la création de fenêtre Pygame."""
        with patch("pygame.display.set_mode", side_effect=AssertionError) as fenetre:
            collecter_jeu("headless")
            fenetre.assert_not_called()

    @pytest.mark.parametrize("nom", JEUX)
    def test_archive_collecte(nom, tmp_path):
        """Conserver les paramètres utilisés et le bilan des deux épisodes."""
        reference = Path(__file__).parent / nom / "config.toml"
        reglages = reference.read_text(encoding="utf-8").replace(
            "[experience]\ngraine = 42",
            f'[experience]\njeu = "{nom}"\ngraine = 17\n'
            'dossier_donnees = "donnees"\ndossier_resultats = "resultats"',
        )
        reglages += (
            "\n[collecte]\nepisodes = 2\n"
            "[enregistrement]\nsauvegarder_images = true\n"
            "[dataset]\nfraction_entrainement = 0.8\n"
            "fraction_validation = 0.1\nfraction_test = 0.1\n"
        )
        chemin = tmp_path / "pipeline.toml"
        chemin.write_text(reglages, encoding="utf-8")
        dossier = collecter(chemin)
        lancement = tmp_path / "resultats" / dossier.name
        assert (lancement / "pipeline.toml").read_bytes() == chemin.read_bytes()
        metadonnees = json.loads(
            (lancement / "metadonnees.json").read_text(encoding="utf-8")
        )
        assert metadonnees["graine"] == 17
        controleur = import_module(f"environnements.{nom}.controleur")
        parametres = json.loads(
            (lancement / "collecte.json").read_text(encoding="utf-8")
        )
        # JSON transforme les tuples (par exemple les touches) en listes.
        assert parametres == json.loads(json.dumps(asdict(controleur.Parametres())))

        manifeste = json.loads((dossier / "manifeste.json").read_text(encoding="utf-8"))
        assert manifeste["jeu"] == nom
        assert manifeste["lancement"] == lancement.name
        lignes = manifeste["episodes"]
        fichiers = sorted(dossier.glob("*.npz"))
        assert len(lignes) == len(fichiers) == 2
        assert [ligne["fichier"] for ligne in lignes] == [
            fichier.name for fichier in fichiers
        ]
        longueurs = []
        tailles = []
        frequences = Counter()
        diagnostics = Counter()
        for ligne, fichier in zip(lignes, fichiers, strict=True):
            episode = charger(fichier)
            assert episode.jeu == nom
            assert episode.graine == ligne["graine"]
            assert episode.reglages == tomllib.loads(reglages)["jeux"][nom]
            assert len(episode.commandes) == ligne["transitions"]
            assert len(episode.images) == len(episode.commandes) + 1
            longueurs.append(len(episode.commandes))
            tailles.append(fichier.stat().st_size)
            touches = Counter(
                touche for commande in episode.commandes for touche in commande
            )
            assert ligne["comptes_touches"] == touches
            assert ligne["octets"] == tailles[-1]
            frequences.update(touches)
            diagnostics.update(ligne["diagnostics"])

        bilan = json.loads((lancement / "bilan.json").read_text(encoding="utf-8"))
        assert bilan["episodes"] == 2
        assert bilan["transitions"] == sum(longueurs)
        assert bilan["min_pas"] == min(longueurs)
        assert bilan["max_pas"] == max(longueurs)
        assert bilan["moyenne_pas"] == sum(longueurs) / 2
        assert bilan["octets_npz"] == sum(tailles)
        assert bilan["diagnostics"] == diagnostics
        assert bilan["frequences_touches"] == {
            touche: nombre / sum(longueurs) for touche, nombre in frequences.items()
        }
        assert bilan["secondes"] > 0
