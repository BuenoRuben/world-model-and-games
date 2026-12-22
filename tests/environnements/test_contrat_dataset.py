"""Exécuter la préparation et la lecture pour chaque environnement détecté."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.collecter import collecter
from scripts.preparer_dataset import preparer_dataset
from utils.config import jeux_disponibles
from utils.dataset import DatasetEpisodes
from utils.enregistrement import charger

JEUX = jeux_disponibles()


if JEUX:
    @pytest.mark.parametrize("nom", JEUX)
    @pytest.mark.parametrize(
        "sauvegarder_images", [True, False], ids=["archivees", "rejouees"]
    )
    def test_dataset_depuis_collecte(nom, sauvegarder_images, tmp_path):
        """Comparer les entrées aux épisodes de référence avec images archivées."""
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
        config = tmp_path / "pipeline.toml"
        config.write_text(reglages, encoding="utf-8")
        complet = collecter(config, nom="full")
        collecte = complet
        if not sauvegarder_images:
            compact = reglages.replace(
                "sauvegarder_images = true", "sauvegarder_images = false"
            )
            config.write_text(compact, encoding="utf-8")
            collecte = collecter(config, nom="compact")
        dossier = preparer_dataset(collecte, "dataset", config)
        dataset = DatasetEpisodes(dossier, "entrainement")
        assert len(dataset.episodes) == 2
        attendu = [charger(chemin) for chemin in sorted(complet.glob("*.npz"))]
        par_graine = {match.graine: match for match in attendu}
        assert len(dataset) == sum(len(match.commandes) for match in attendu)
        assert not len(DatasetEpisodes(dossier, "test"))
        assert not len(DatasetEpisodes(dossier, "validation"))
        decalage = 0
        for ligne in dataset.episodes:
            match = par_graine[ligne["graine"]]
            source = charger(collecte / ligne["fichier"])
            assert (source.images is not None) == sauvegarder_images
            with np.load(dossier / "commandes" / ligne["fichier"]) as archive:
                assert archive["commandes"].dtype == np.bool_
            images = (match.images.astype(np.float32) - dataset.pixel_min)
            images /= dataset.pixel_max - dataset.pixel_min
            for pas in (0, len(match.commandes) - 1):
                historique, commande, cible = dataset[decalage + pas]
                debut = max(0, pas + 1 - dataset.longueur_historique)
                fenetre = images[debut:pas + 1]
                manquantes = dataset.longueur_historique - len(fenetre)
                remplissage = np.repeat(images[:1], manquantes, axis=0)
                fenetre = np.concatenate((remplissage, fenetre))
                torch.testing.assert_close(historique, torch.from_numpy(fenetre))
                torch.testing.assert_close(cible, torch.from_numpy(images[pas + 1]))
                actives = {
                    touche for touche, valeur in zip(dataset.vocabulaire, commande)
                    if valeur
                }
                assert actives == set(match.commandes[pas])
            decalage += len(match.commandes)
