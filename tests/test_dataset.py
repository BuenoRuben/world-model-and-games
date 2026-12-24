"""Vérifier les historiques et l'encodage sur des données de référence explicites."""

import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

from utils.dataset import DatasetEpisodes, encoder_commandes, vocabulaire_clavier
from utils.enregistrement import Enregistrement, charger


def test_vocabulaire_clavier():
    """Conserver les touches connues même absentes et une touche observée inconnue."""
    episodes = [{"comptes_touches": {"z": 3, "custom": 1}}]
    vocabulaire = vocabulaire_clavier(episodes)
    assert {"z", "s", "up", "down", "escape", "custom"} <= set(vocabulaire)
    assert vocabulaire == sorted(set(vocabulaire))


def test_encoder_commandes():
    """Distinguer les colonnes, les pressions simultanées et l'absence de touche."""
    resultat = encoder_commandes([["z", "x"], ["z", "s"], []], ["s", "x", "z"])
    attendu = np.array([[0, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=np.bool_)
    np.testing.assert_array_equal(resultat, attendu, strict=True)


@pytest.fixture
def preparer_reference(tmp_path):
    """Écrire deux épisodes de quatre pas, avec des pixels repérables."""
    collecte = tmp_path / "collecte"
    dossier = tmp_path / "dataset"
    dossier_commandes = dossier / "commandes"
    dossier_commandes.mkdir(parents=True)
    vocabulaire = ["s", "x", "z"]
    commandes = [["z", "x"], ["s", "z"], [], ["s"]]
    encode = np.array([[0, 1, 1], [1, 0, 1], [0, 0, 0], [1, 0, 0]],
                      dtype=np.bool_)
    lignes = []
    for graine, pixels in [(11, [0, 20, 40, 60, 80]), (22, [100, 120, 140, 160, 255])]:
        images = np.array(pixels, dtype=np.uint8).reshape(5, 1, 1, 1)
        nom_fichier = f"{graine}.npz"
        Enregistrement("reference", {}, graine, commandes, images).sauvegarder(
            collecte, nom_fichier=nom_fichier
        )
        np.savez_compressed(dossier_commandes / nom_fichier, commandes=encode)
        lignes.append({"fichier": nom_fichier, "graine": graine, "transitions": 4})

    def creer(longueur_historique):
        """Fixer la longueur du contexte sans changer les images de référence."""
        metadonnees = {
            "version": 2, "collecte": "../collecte", "touches": vocabulaire,
            "longueur_historique": longueur_historique, "forme_image": [1, 1, 1],
            "pixel_min": 0, "pixel_max": 255, "partitions": {"entrainement": lignes},
        }
        (dossier / "partitions.json").write_text(
            json.dumps(metadonnees), encoding="utf-8"
        )
        return DatasetEpisodes(dossier, "entrainement")

    return creer


@pytest.mark.parametrize("longueur_historique, attendu", [
    (1, [[0], [60], [100], [140]]),
    (2, [[0, 0], [40, 60], [100, 100], [120, 140]]),
    (4, [[0, 0, 0, 0], [0, 20, 40, 60], [100, 100, 100, 100], [100, 100, 120, 140]]),
    (10, [[0] * 10, [0] * 7 + [20, 40, 60],
          [100] * 10, [100] * 8 + [120, 140]]),
], ids=["un", "deux", "quatre", "dix"])
def test_historiques_episodes(preparer_reference, longueur_historique, attendu):
    """Ne pas mélanger deux épisodes et garder la commande qui produit la cible."""
    dataset = preparer_reference(longueur_historique)
    assert len(dataset) == 8
    # Début A, dernier pas A, début B, puis troisième pas B.
    echantillons = [(0, [0, 1, 1], 20), (3, [1, 0, 0], 80),
                    (4, [0, 1, 1], 120), (6, [0, 0, 0], 160)]
    for echantillon, images in zip(echantillons, attendu, strict=True):
        indice, commande_attendue, cible = echantillon
        historique, commande, image_suivante = dataset[indice]
        assert historique.shape == (longueur_historique, 1, 1, 1)
        torch.testing.assert_close(historique.flatten(), torch.tensor(images) / 255)
        torch.testing.assert_close(
            commande, torch.tensor(commande_attendue, dtype=torch.float32)
        )
        torch.testing.assert_close(image_suivante, torch.tensor([[[cible / 255]]]))


def test_cache_episode(preparer_reference):
    """Charger un seul épisode jusqu'au prochain changement de contexte."""
    with patch("utils.dataset.charger", wraps=charger) as lecteur:
        dataset = preparer_reference(2)
        lecteur.assert_not_called()
        dataset[0]
        dataset[1]
        assert lecteur.call_count == 1
        dataset[4]
        assert lecteur.call_count == 2
        dataset[0]
        assert lecteur.call_count == 3


def test_types_entrees_modele(preparer_reference):
    """N'exposer que trois tenseurs flottants avec les valeurs normalisées."""
    dataset = preparer_reference(1)
    premier, commande, _ = dataset[0]
    _, _, dernier = dataset[7]
    assert len(dataset[0]) == 3
    assert premier.dtype == commande.dtype == dernier.dtype == torch.float32
    torch.testing.assert_close(premier, torch.zeros((1, 1, 1, 1)))
    torch.testing.assert_close(dernier, torch.ones((1, 1, 1)))
    torch.testing.assert_close(commande, torch.tensor([0., 1., 1.]))


# Les images finales 80 et 255 servent seulement de cibles de la dynamique.
HISTORIQUES = [[0, 0], [0, 20], [20, 40], [40, 60],
               [100, 100], [100, 120], [120, 140], [140, 160]]


@pytest.mark.parametrize("taille, tailles", [(3, [3, 3, 2]), (64, [8])])
def test_batchs_entre_episodes(preparer_reference, taille, tailles):
    """Compléter le batch avec B en répétant la première image de B dans sa fenêtre."""
    batchs = list(preparer_reference(2).batchs_historiques(taille))
    assert [len(batch) for batch in batchs] == tailles
    attendu = torch.tensor(HISTORIQUES).reshape(8, 2, 1, 1, 1) / 255
    torch.testing.assert_close(torch.cat(batchs), attendu)


def test_melange_complet(preparer_reference):
    """Conserver chaque fenêtre une seule fois après permutation."""
    genere = preparer_reference(2).batchs_historiques(3, np.random.default_rng(42))
    pixels = (torch.cat(list(genere)).reshape(8, 2) * 255).round().tolist()
    assert sorted(pixels) == HISTORIQUES
    assert pixels != HISTORIQUES


def test_melange_reproductible(preparer_reference):
    """Retrouver les mêmes batchs à partir de deux générateurs de même graine."""
    dataset = preparer_reference(2)
    a = dataset.batchs_historiques(3, np.random.default_rng(42))
    b = dataset.batchs_historiques(3, np.random.default_rng(42))
    torch.testing.assert_close(list(a), list(b))


def test_une_lecture_par_episode(preparer_reference):
    """Éviter de décompresser à nouveau un épisode à chaque changement de batch."""
    dataset = preparer_reference(2)
    with patch("utils.dataset.charger", wraps=charger) as lecteur:
        list(dataset.batchs_historiques(3, np.random.default_rng(42)))
    assert sorted(appel.args[0].name for appel in lecteur.call_args_list) == [
        "11.npz", "22.npz",
    ]


def test_batch_independant_du_tampon(preparer_reference):
    """La réutilisation du tampon ne doit pas écraser le premier batch."""
    parcours = preparer_reference(2).batchs_historiques(3)
    premier = next(parcours)
    copie = premier.clone()
    list(parcours)
    assert torch.equal(premier, copie)


def test_fenetres_visionneuse(preparer_reference):
    """8.8. Exclure le passé du match précédent et la cible finale 255."""
    donnees = preparer_reference(2)
    historiques = donnees.historiques_episode(1)
    attendu = torch.tensor([[100, 100], [100, 120], [120, 140], [140, 160]]) / 255
    assert torch.equal(historiques.reshape(4, 2), attendu)
