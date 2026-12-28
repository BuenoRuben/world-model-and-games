"""Contrôler la sauvegarde, le chargement et l’arrêt anticipé sur CPU."""

import csv
import json
import shutil
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from models.autoencoders import AutoencodeurConvolutif, charger_autoencodeur
from models.base import Modele
from models.sauvegarde import sauvegarder_poids
from scripts.entrainer import entrainer


def espionner_evaluation(effet=Modele.evaluer):
    """Observer les évaluations de l'AE en exécutant le vrai calcul."""
    return patch.object(AutoencodeurConvolutif, "evaluer", autospec=True,
                        side_effect=effet)


def modifier(chemin, *remplacements):
    """Modifier exclusivement le TOML temporaire du cas courant."""
    texte = chemin.read_text(encoding="utf-8")
    for ancien, nouveau in remplacements:
        assert ancien in texte
        texte = texte.replace(ancien, nouveau)
    chemin.write_text(texte, encoding="utf-8")


@pytest.fixture
def creation(experience_ae):
    """Nommer un AE conjoint entraîné sur des fenêtres de quatre images."""
    chemin = experience_ae()
    modifier(chemin, ('"separe"', '"conjoint"'),
             ("[autoencodeur]", '[autoencodeur]\nnom = "pong"'),
             ("[dynamique]", '[dynamique]\nnom = "pong"'))
    return chemin


@pytest.fixture
def archive(creation):
    """Créer une sauvegarde et préparer sa lecture depuis le même TOML."""
    dossier = entrainer(creation).autoencodeur
    charger_les_deux(creation)
    return dossier


def charger_les_deux(chemin):
    """Passer l'AE et la dynamique en chargement."""
    modifier(chemin, ("[autoencodeur]", '[autoencodeur]\nmode = "chargement"'),
             ("[dynamique]", '[dynamique]\nmode = "chargement"'))


def lire(dossier):
    """Recharger exactement le modèle demandé depuis la racine temporaire."""
    return charger_autoencodeur("demo", dossier.name, racine=dossier.parents[2])


def contenu(dossier):
    """Repérer les écritures et les nouveaux dossiers dans les résultats."""
    return {p: p.read_bytes() if p.is_file() else None for p in dossier.rglob("*")}


def test_collisions(creation):
    """6.1. Une nouvelle création préserve chaque archive antérieure."""
    premier = entrainer(creation).autoencodeur
    initial = contenu(premier)
    modifier(creation, ("graine = 42", "graine = 43"))
    second = entrainer(creation).autoencodeur
    suivant = contenu(second)
    troisieme = entrainer(creation).autoencodeur
    assert [premier.name, second.name, troisieme.name] == ["pong", "pong-1", "pong-2"]
    assert contenu(premier) == initial
    assert contenu(second) == suivant


def test_nom_exact(creation):
    """6.2. Choisir les poids du deuxième essai sans nouvelle expérience."""
    for graine in range(43, 46):
        modifier(creation, (f"graine = {graine - 1}", f"graine = {graine}"))
        dossier = entrainer(creation).autoencodeur
    racine = dossier.parent
    avant = contenu(racine)
    for section in ("autoencodeur", "dynamique"):
        modifier(creation, (f'[{section}]\nnom = "pong"',
                            f'[{section}]\nnom = "pong-1"\nmode = "chargement"'))
    with (
        patch.object(AutoencodeurConvolutif, "entrainer") as apprentissage,
        espionner_evaluation() as mesure,
    ):
        selection = entrainer(creation, validation_seule=True).autoencodeur
    apprentissage.assert_not_called()
    assert selection == racine / "pong-1"
    attendus = torch.load(selection / "poids.pt", weights_only=True)
    charge = mesure.call_args.args[0]
    torch.testing.assert_close(charge.state_dict(), attendus, rtol=0, atol=0)
    assert contenu(racine) == avant


def test_nom_absent(creation):
    """6.3. Une faute de nom ne crée même pas la racine des résultats."""
    modifier(creation, ("[autoencodeur]", '[autoencodeur]\nmode = "chargement"'))
    with pytest.raises(FileNotFoundError, match="pong"):
        entrainer(creation)
    assert not (creation.parent / "runs").exists()


def test_architecture_archivee(archive, creation):
    """6.4. Ignorer les nouveaux réglages du lanceur à la restauration."""
    modifier(creation, ("dimension_latente = 16", "dimension_latente = 64"),
             ("longueur_historique = 4", "longueur_historique = 2"))
    with espionner_evaluation() as mesure:
        entrainer(creation, validation_seule=True)
    modele = mesure.call_args.args[0]
    assert modele.dimension_latente == 16
    assert modele.forme_entree == (4, 1, 8, 8)
    poids = torch.load(archive / "poids.pt", weights_only=True)
    torch.testing.assert_close(modele.state_dict(), poids, rtol=0, atol=0)


def test_reconstruction_identique(creation):
    """6.5. Comparer les pixels calculés avant écriture et après relecture."""
    images = torch.linspace(0, 1, 256).reshape(1, 4, 1, 8, 8)
    predictions = []

    def enregistrer(modele, dossier, bilan):
        """Conserver la sortie exacte de l'AE avant sérialisation."""
        if isinstance(modele, AutoencodeurConvolutif):
            predictions.append(modele(images).detach().clone())
        sauvegarder_poids(modele, dossier, bilan)

    with patch("scripts.entrainer.sauvegarder_poids", side_effect=enregistrer):
        dossier = entrainer(creation).autoencodeur
    assert torch.equal(lire(dossier)(images), predictions[0])


def test_gradient_residuel(archive):
    """6.6. Une étape SGD tardive ne doit pas appliquer les anciens gradients."""
    modele = lire(archive)
    modele.fige = False
    optimiseur = torch.optim.SGD(modele.parameters(), lr=0.1)
    modele(torch.ones(1, 4, 1, 8, 8)).sum().backward()
    assert any(p.grad is not None and p.grad.any() for p in modele.parameters())
    avant = deepcopy(modele.state_dict())
    modele.fige = True
    optimiseur.step()
    assert all(p.grad is None for p in modele.parameters())
    torch.testing.assert_close(modele.state_dict(), avant, rtol=0, atol=0)


def test_poids_manquants(archive):
    """6.8. Refuser une archive privée du fichier de poids."""
    (archive / "poids.pt").unlink()
    with pytest.raises(FileNotFoundError, match="poids.pt"):
        lire(archive)


def test_sans_dataset(archive, tmp_path):
    """6.9. Recharger et décoder sans accès aux données d’entraînement."""
    (tmp_path / "data").rename(tmp_path / "hors_ligne")
    images = torch.ones(1, 4, 1, 8, 8)
    assert lire(archive)(images).shape == images.shape


def test_degel_regel(archive):
    """6.11. Le dégel réactive aussi le mode entraînement des sous-modules."""
    modele = lire(archive)
    for etape, fige in enumerate((True, False, True)):
        if etape:
            modele.fige = fige
        assert modele.fige is fige
        assert all(m.training == (not fige) for m in modele.modules())
        assert all(p.requires_grad == (not fige) for p in modele.parameters())


def test_patience_nulle(creation):
    """6.14. Refuser une patience nulle avant de créer les résultats."""
    modifier(creation, ("[autoencodeur]", "[autoencodeur]\npatience = 0"))
    with pytest.raises(ValueError, match="patience"):
        entrainer(creation)
    assert not (creation.parent / "runs").exists()


def test_autre_dataset(archive, creation):
    """6.15. Évaluer une autre partition avec un batch réduit en lecture seule."""
    avant = contenu(archive.parent)
    datasets = creation.parent / "data/demo/datasets"
    autre = datasets / "autre"
    shutil.copytree(datasets / "mon_dataset/commandes", autre / "commandes")
    fichier = datasets / "mon_dataset/partitions.json"
    meta = json.loads(fichier.read_text(encoding="utf-8"))
    meta["partitions"]["validation"] = meta["partitions"]["entrainement"]
    (autre / "partitions.json").write_text(json.dumps(meta), encoding="utf-8")
    modifier(creation, ("mon_dataset", "autre"), ("batch_size = 3", "batch_size = 2"))
    with espionner_evaluation() as mesure:
        entrainer(creation, validation_seule=True)
    mesure.assert_called_once()
    _, donnees, taille = mesure.call_args.args
    assert donnees.dossier == autre
    assert donnees.episodes[0]["graine"] == 1
    assert taille == 2
    assert contenu(archive.parent) == avant


def test_historique_incompatible(archive, creation):
    """6.16. Refuser deux images pour un AE conjoint qui en attend quatre."""
    fichier = creation.parent / "data/demo/datasets/mon_dataset/partitions.json"
    meta = json.loads(fichier.read_text(encoding="utf-8"))
    meta["longueur_historique"] = 2
    fichier.write_text(json.dumps(meta), encoding="utf-8")
    with patch.object(AutoencodeurConvolutif, "evaluer") as mesure:
        with pytest.raises(ValueError, match="Dataset incompatible"):
            entrainer(creation, validation_seule=True)
    mesure.assert_not_called()


@pytest.mark.parametrize("pertes, plafond, arret, meilleure", [
    pytest.param([0.5] * 6, 6, 3, 1, id="6.10-plateau"),
    pytest.param([0.4, 0.4, 0.3, 0.3, 0.35, 0.4], 6, 5, 3, id="6.12-remise-a-zero"),
    pytest.param([0.4, 0.3, 0.2], 3, 3, 3, id="6.17-plafond"),
])
def test_patience(experience_ae, pertes, plafond, arret, meilleure):
    """Contrôler le calendrier et les poids réels avec des BCE imposées."""
    chemin = experience_ae(epochs=plafond)
    modifier(chemin, ("[autoencodeur]", "[autoencodeur]\npatience = 2"))
    poids = []
    scores = [0.5, *pertes]

    def validation(modele, *args, **kwargs):
        """Conserver les états de l’époque zéro et des époques entraînées."""
        mesures = Modele.evaluer(modele, *args, **kwargs)
        mesures["modele"]["bce"] = scores[len(poids)]
        poids.append(deepcopy(modele.state_dict()))
        return mesures

    with espionner_evaluation(validation):
        dossier = entrainer(chemin).autoencodeur
    with (dossier / "metriques.csv").open(encoding="utf-8", newline="") as fichier:
        epochs = [int(ligne["epoch"]) for ligne in csv.DictReader(fichier)]
    assert epochs == list(range(arret + 1))
    meta = json.loads((dossier / "metadonnees.json").read_text(encoding="utf-8"))
    assert meta["meilleure_epoque"] == meilleure
    assert meta["meilleure_validation"] == scores[meilleure]
    torch.testing.assert_close(lire(dossier).state_dict(), poids[meilleure],
                               atol=0, rtol=0)


def test_selection_mse_et_test_final(experience_ae):
    """6.13. Tester une fois les poids de l’époque 2 malgré la BCE minimale à 3."""
    chemin = experience_ae(epochs=3, test_final=True)
    modifier(chemin, ("binary_cross_entropy", "mse"))
    poids = []
    sur_test = []
    scores = [(0.8, 0.6), (0.3, 0.5), (0.1, 0.4), (0.2, 0.3)]

    def evaluation(modele, dataset, *args, **kwargs):
        """Imposer les scores de validation et contrôler les poids testés."""
        if dataset.episodes[0]["graine"] == 3:
            sur_test.append(1)
            torch.testing.assert_close(
                modele.state_dict(), poids[2], atol=0, rtol=0
            )
            return Modele.evaluer(modele, dataset, *args, **kwargs)
        mesures = Modele.evaluer(modele, dataset, *args, **kwargs)
        mse, bce = scores[len(poids)]
        mesures["modele"].update(mse=mse, bce=bce)
        poids.append(deepcopy(modele.state_dict()))
        return mesures

    with espionner_evaluation(evaluation):
        dossier = entrainer(chemin, test_final=True).autoencodeur
    assert len(sur_test) == 1
    assert len(poids) == 4
    torch.testing.assert_close(lire(dossier).state_dict(), poids[2], atol=0, rtol=0)
