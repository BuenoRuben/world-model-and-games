"""Vérifier les modes du lanceur et le rechargement d'un world model sur disque."""

import csv
import json
import re
import shutil
from unittest.mock import patch

import pytest
import torch

from models.chargement import charger_world_model
from models.world_model import WorldModel
from scripts.entrainer import entrainer


def regler(chemin, section, **valeurs):
    """Ajouter ou remplacer des clés d'une section du TOML temporaire."""
    avant, titre, reste = chemin.read_text(encoding="utf-8").partition(f"[{section}]\n")
    assert titre
    corps, crochet, suite = reste.partition("\n[")
    for cle, valeur in valeurs.items():
        corps = re.sub(rf"(?m)^{cle} = .*\n?", "", corps)
        if valeur is not None:
            texte = json.dumps(valeur)
            if isinstance(valeur, dict):
                # Une table TOML en ligne : { cle = valeur }.
                texte = f"{{ {', '.join(f'{c} = {v}' for c, v in valeur.items())} }}"
            corps = f"{cle} = {texte}\n{corps}"
    chemin.write_text(avant + titre + corps + crochet + suite, encoding="utf-8")


def contenu(dossier):
    """Relever chaque fichier et dossier pour détecter toute écriture."""
    return {p: p.read_bytes() if p.is_file() else None for p in dossier.rglob("*")}


@pytest.fixture
def chemin(experience_ae):
    """Nommer les deux réseaux à créer."""
    chemin = experience_ae()
    regler(chemin, "autoencodeur", nom="ae")
    regler(chemin, "dynamique", nom="dyn")
    return chemin


@pytest.fixture
def entraines(chemin):
    """Entraîner les deux réseaux, puis demander leur chargement."""
    entrainer(chemin)
    regler(chemin, "autoencodeur", mode="chargement")
    regler(chemin, "dynamique", mode="chargement")
    return chemin


def test_nouvelle_dynamique(entraines):
    """6. Réutiliser l'AE pour une seconde dynamique sans toucher à ses fichiers."""
    dossier_ae = entraines.parent / "runs/demo/autoencodeurs"
    avant = contenu(dossier_ae)
    regler(entraines, "dynamique", mode="creation", nom="seconde")
    sorties = entrainer(entraines)
    assert contenu(dossier_ae) == avant
    assert (sorties.dynamique / "poids.pt").is_file()
    assert sorties.world_model.name == "seconde"
    references = (sorties.world_model / "modele.json").read_text(encoding="utf-8")
    assert json.loads(references) == {"autoencodeur": "ae", "dynamique": "seconde"}


def test_nouvel_ae_ancienne_dynamique(entraines, capsys):
    """7. Permettre cet assemblage, sans réentraîner la dynamique ni le taire."""
    dossier_dynamiques = entraines.parent / "runs/demo/dynamiques"
    avant = contenu(dossier_dynamiques)
    regler(entraines, "autoencodeur", mode="creation", nom="nouveau")
    capsys.readouterr()
    sorties = entrainer(entraines)
    # Un message avant l'entraînement et un rappel à la fin.
    journal = capsys.readouterr().out
    assert journal.count("ATTENTION : NOUVEL AE AVEC UNE ANCIENNE DYNAMIQUE") == 2
    assert (sorties.autoencodeur / "poids.pt").is_file()
    assert contenu(dossier_dynamiques) == avant
    references = (sorties.world_model / "modele.json").read_text(encoding="utf-8")
    assert json.loads(references) == {"autoencodeur": "nouveau", "dynamique": "dyn"}


def test_evaluation_sans_ecriture(entraines, capsys):
    """8. Mesurer les deux modèles chargés en laissant tous les résultats intacts."""
    resultats = entraines.parent / "runs"
    avant = contenu(resultats)
    capsys.readouterr()
    entrainer(entraines, validation_seule=True)
    assert capsys.readouterr().out.count("Validation modele") == 2
    assert contenu(resultats) == avant


def test_world_model_recharge(chemin):
    """9. Comparer le modèle en mémoire à celui relu depuis son seul nom."""
    en_memoire = []

    def conserver(*reseaux):
        """Garder accès au modèle entraîné par le lanceur."""
        en_memoire.append(WorldModel(*reseaux))
        return en_memoire[-1]

    with patch("scripts.entrainer.WorldModel", side_effect=conserver):
        entrainer(chemin)
    recharge, _ = charger_world_model("demo", "dyn", racine=chemin.parent / "runs")
    # Deux fenêtres de quatre images 8 x 8, sans touche puis avec la touche z.
    images = torch.linspace(0, 1, 512).reshape(2, 4, 1, 8, 8)
    touches = torch.tensor([[0.], [1.]])
    assert recharge.fige
    with torch.no_grad():
        attendu = en_memoire[0].eval()(images, touches)
        assert torch.equal(recharge(images, touches), attendu)


def test_autre_autoencodeur(chemin):
    """10. Deux AE de mêmes dimensions ne sont pas interchangeables."""
    entrainer(chemin)
    assert entrainer(chemin).autoencodeur.name == "ae-1"
    regler(chemin, "autoencodeur", nom="ae-1", mode="chargement")
    regler(chemin, "dynamique", mode="chargement")
    with pytest.raises(ValueError, match="attend l'AE ae$"):
        entrainer(chemin, validation_seule=True)


def test_touches_differentes(entraines):
    """11. Une touche x au lieu de z garde la même taille mais change de sens."""
    fichier = entraines.parent / "data/demo/datasets/mon_dataset/partitions.json"
    meta = json.loads(fichier.read_text(encoding="utf-8"))
    assert meta["touches"] == ["z"]
    fichier.write_text(json.dumps(dict(meta, touches=["x"])), encoding="utf-8")
    with pytest.raises(ValueError, match="touches"):
        entrainer(entraines, validation_seule=True)


def test_autre_dataset_signale(entraines, capsys):
    """12. Avertir pour chaque réseau, uniquement si le dataset a changé de nom."""
    capsys.readouterr()
    entrainer(entraines, validation_seule=True)
    assert "ATTENTION" not in capsys.readouterr().out
    datasets = entraines.parent / "data/demo/datasets"
    shutil.copytree(datasets / "mon_dataset", datasets / "copie")
    regler(entraines, "entrainement", dataset="copie")
    entrainer(entraines, validation_seule=True)
    journal = capsys.readouterr().out
    for composant in ("autoencodeur", "dynamique"):
        assert f"ATTENTION : {composant} appris sur le dataset mon_dataset" in journal
    assert journal.count("Validation modele") == 2


def test_ancien_emplacement_loss(chemin):
    """13. La loss sous l'AE n'est plus lue."""
    regler(chemin, "entrainement", loss=None)
    regler(chemin, "autoencodeur", loss="binary_cross_entropy")
    with pytest.raises(ValueError, match="entrainement.loss"):
        entrainer(chemin)


def test_batch_nul(chemin):
    """14. Refuser le réglage de la dynamique avant même d'entraîner l'AE."""
    regler(chemin, "dynamique", batch_size=0)
    with pytest.raises(ValueError, match="dynamique.batch_size"):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


def test_ae_charge_adapte(entraines):
    """8. Adapter une copie de l'AE, et recharger les deux réseaux ensemble."""
    runs = entraines.parent / "runs"
    original = runs / "demo/autoencodeurs/ae"
    avant = contenu(original)
    regler(entraines, "dynamique", mode="creation", nom="adaptee")
    regler(entraines, "autoencodeur.encodeur", gel=0.9)
    regler(entraines, "autoencodeur.decodeur", gel=0.9)
    en_memoire = []

    def conserver(*reseaux):
        """Garder accès au modèle entraîné par le lanceur."""
        en_memoire.append(WorldModel(*reseaux))
        return en_memoire[-1]

    with patch("scripts.entrainer.WorldModel", side_effect=conserver):
        sorties = entrainer(entraines)
    assert contenu(original) == avant
    assert sorties.autoencodeur.name == "adaptee"
    meta = json.loads((sorties.autoencodeur / "metadonnees.json").read_text("utf-8"))
    assert meta["autoencodeur_origine"] == "ae"
    poids = [torch.load(dossier / "poids.pt", weights_only=True)
             for dossier in (original, sorties.autoencodeur)]
    assert any(not torch.equal(poids[0][nom], poids[1][nom]) for nom in poids[0])
    recharge, _ = charger_world_model("demo", "adaptee", racine=runs)
    images = torch.linspace(0, 1, 512).reshape(2, 4, 1, 8, 8)
    touches = torch.tensor([[0.], [1.]])
    with torch.no_grad():
        attendu = en_memoire[0].eval()(images, touches)
        assert torch.equal(recharge(images, touches), attendu)


@pytest.mark.parametrize("gel", [1.5, -0.1])
def test_gel_impossible(chemin, gel):
    """9. Refuser un gel hors de [0, 1] avant de créer un dossier."""
    regler(chemin, "autoencodeur.encodeur", gel=gel)
    with pytest.raises(ValueError, match="autoencodeur.encodeur.gel"):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


def test_bruit_negatif(chemin):
    """15. Refuser un bruit négatif avant de créer un dossier."""
    regler(chemin, "entrainement", bruit_latent=-0.1)
    with pytest.raises(ValueError, match="bruit_latent"):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


@pytest.mark.parametrize("metrique", [
    "utils.custom.fichier_absent.simulation_exacte",
    "utils.custom.metrique_simulation_exacte.absente",
    "utils.config.CONFIG_DEFAUT",
], ids=["fichier", "fonction", "pas_une_fonction"])
def test_metrique_introuvable(chemin, metrique):
    """16. Citer le chemin fautif avant de créer un dossier."""
    regler(chemin, "dynamique", metrique_early_stopping=metrique)
    with pytest.raises(ValueError, match=re.escape(metrique)):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


def test_metrique_du_toml_au_resultat(chemin, tmp_path, monkeypatch):
    """17. Appeler la fonction du TOML sur la validation et archiver son score."""
    (tmp_path / "ma_metrique.py").write_text(
        "def noter(modele, dataset, reglages):\n"
        "    return dataset.episodes[0]['graine'] + reglages['pas_simulation']\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(tmp_path)
    regler(chemin, "dynamique", metrique_early_stopping="ma_metrique.noter",
           pas_simulation=40)
    sorties = entrainer(chemin)
    with (sorties.dynamique / "metriques.csv").open(encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    # La partie de validation a la graine 2. Un bilan initial et une époque.
    assert [float(ligne["score"]) for ligne in lignes] == [42, 42]
    assert all(float(ligne["val_bce"]) > 0 for ligne in lignes)
    _, meta = charger_world_model("demo", "dyn", racine=chemin.parent / "runs")
    assert meta["metrique_early_stopping"] == "ma_metrique.noter"
    assert meta["meilleure_validation"] == 42


@pytest.mark.parametrize("cle, valeur, erreur", [
    ("optimizer_params", {"inconnu": 1}, "inconnu"),
    ("optimizer_params", {"lr": 1}, "learning_rate au lieu de lr"),
    ("optimizer_params", {"weight_decay": -1}, "weight_decay"),
    ("optimizer", "torch.optim.Absent", "torch.optim.Absent"),
    ("lr_scheduler", "torch.optim.lr_scheduler.Absent", "lr_scheduler.Absent"),
    ("lr_scheduler", "torch.optim.lr_scheduler.CosineAnnealingLR", "T_max"),
    ("lr_scheduler", "torch.optim.lr_scheduler.ReduceLROnPlateau", "pris en charge"),
], ids=["parametre", "lr", "negatif", "optimiseur", "scheduler", "T_max", "plateau"])
def test_optimisation_refusee(chemin, cle, valeur, erreur):
    """18. Nommer le réglage fautif de la dynamique avant de créer un dossier."""
    regler(chemin, "dynamique", **{cle: valeur})
    with pytest.raises(ValueError, match=f"dynamique.*{re.escape(erreur)}"):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


@pytest.mark.parametrize("melanges", [0, 1.5])
def test_melange_impossible(chemin, melanges):
    """19. Exiger un nombre entier de parties avant de créer un dossier."""
    regler(chemin, "entrainement", episodes_melanges=melanges)
    with pytest.raises(ValueError, match="episodes_melanges"):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


@pytest.mark.parametrize("sections, erreur", [
    ("[losses.inconnue]", "inconnue"),
    ("[losses.reconstruction]\nlambda = -1", "losses.reconstruction.lambda"),
    ("[losses.consistency]\nfonction = 'utils.losses.absente'", "utils.losses.absente"),
    ("[losses.prediction]\nlambda = 0", "lambda non nul"),
], ids=["nom", "negatif", "fonction", "tout_a_zero"])
def test_losses_refusees(chemin, sections, erreur):
    """20. Refuser une section [losses] fausse avant de créer un dossier."""
    with chemin.open("a", encoding="utf-8") as fichier:
        fichier.write(f"\n{sections}\n")
    with pytest.raises(ValueError, match=re.escape(erreur)):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


@pytest.mark.parametrize("pas_latents, batch_size, melanges, erreur", [
    (-1, 64, 1, "exige dynamique.batch_size = -1"),
    (4, -1, 2, "exige entrainement.episodes_melanges = 1"),
    (-2, 64, 1, "pas_latents"),
], ids=["sans_partie_entiere", "parties_melangees", "trop_petit"])
def test_pas_latents_refuse(chemin, pas_latents, batch_size, melanges, erreur):
    """21. Expliquer quoi changer avant de créer un dossier."""
    regler(chemin, "entrainement", pas_latents=pas_latents, episodes_melanges=melanges)
    regler(chemin, "dynamique", batch_size=batch_size)
    with pytest.raises(ValueError, match=re.escape(erreur)):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()


def test_poids_pas_introuvable(chemin):
    """22. Refuser un chemin faux avant de créer un dossier."""
    regler(chemin, "entrainement", poids_pas="utils.custom.poids_pas.absent")
    with pytest.raises(ValueError, match="utils.custom.poids_pas.absent"):
        entrainer(chemin)
    assert not (chemin.parent / "runs").exists()
