"""Comparer la visionneuse aux historiques et aux poids réels sur CPU."""

import json
from unittest.mock import patch

import numpy as np
import pygame
import pytest
import torch

from models.autoencoders import AutoencodeurConvolutif
from scripts.entrainer import entrainer
from scripts.visualiser_ae import visualiser
from utils.bandeau_relecture import BandeauRelecture
from utils.config import charger_config
from utils.dataset import DatasetEpisodes
from utils.enregistrement import Enregistrement
from models.mesures import mesurer_reconstruction
from utils.visionneuse_ae import Visionneuse
from utils.visualisation_ae import SourceAE, colorer_erreurs, reconstruire


@pytest.fixture
def configuration(experience_ae):
    """Ajouter deux épisodes de test distincts à l’expérience temporaire."""
    chemin = experience_ae(test_final=True)
    texte = chemin.read_text(encoding="utf-8")
    chemin.write_text(texte.replace("[autoencodeur]", '[autoencodeur]\nnom = "a"'),
                      encoding="utf-8")
    racine = chemin.parent / "data"
    fichier = racine / "demo/datasets/mon_dataset/partitions.json"
    meta = json.loads(fichier.read_text(encoding="utf-8"))
    episodes = []
    for graine in (11, 22):
        images = np.zeros((5, 1, 8, 8), dtype=np.uint8)
        for i in range(5):
            images[i, 0, i, graine // 11] = 1
        match = Enregistrement("demo", {}, graine, [[], [], [], []], images)
        archive = match.sauvegarder(racine / "collecte")
        episodes.append(dict(fichier=archive.name, graine=graine, transitions=4))
    meta["partitions"]["test"] = episodes
    fichier.write_text(json.dumps(meta), encoding="utf-8")
    return chemin


@pytest.fixture
def ecran(monkeypatch):
    """Isoler l’affichage et les événements de la fenêtre virtuelle."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        yield pygame.display.set_mode((1100, 720))
    finally:
        pygame.display.quit()


@pytest.fixture
def vue(configuration, ecran):
    """Utiliser les poids d’une expérience CPU et les deux épisodes du test."""
    entrainer(configuration)
    lecteur = Visionneuse(SourceAE(configuration), "a", "test", 1, 10)
    lecteur.dessiner(ecran)
    return lecteur


def clic(rect):
    """Cliquer au centre de la zone réellement dessinée."""
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center)


@pytest.mark.parametrize("encodage", ["separe", "conjoint"])
def test_lots_incomplets(configuration, encodage):
    """8.1. Comparer les quatre fenêtres du lot 3 + 1 aux appels individuels."""
    dossier = configuration.parent / "data/demo/datasets/mon_dataset"
    donnees = DatasetEpisodes(dossier, "test")
    ae = charger_config(configuration)["autoencodeur"]
    ae["encodage"] = encodage
    modele = AutoencodeurConvolutif((1, 8, 8), ae, longueur_historique=4)
    modele.fige = True
    images, sorties = reconstruire(modele, donnees, 1, 3)
    assert sorties.shape == (4, 4, 1, 8, 8)
    for i in range(4):
        torch.testing.assert_close(sorties[i], modele(images[i]), atol=1e-6, rtol=1e-5)


def test_selection_liee(vue, ecran):
    """8.2. Sélectionner t−2 dans la série de quatre images du quatrième pas."""
    vue.pas = 3
    vue.dessiner(ecran)
    assert vue.selection == 3
    miniature = next(rect for cle, rect in vue.actions.items()
                     if isinstance(cle, tuple) and cle[:2] == ("image", 1))
    vue.traiter(clic(miniature))
    with patch.object(vue, "image", wraps=vue.image) as afficher:
        vue.dessiner(ecran)
    grandes = [pixels for (pixels, cadre), _ in afficher.call_args_list
               if cadre.h > 100]
    assert vue.selection == 1
    assert len(grandes) == 2
    assert torch.equal(grandes[0], vue.images[3, 1])
    assert torch.equal(grandes[1], vue.rendu[1])  # rendu seuillé du pas affiché


def test_erreur_monochrome():
    """8.3. Une intensité de 0,25 au lieu de 1 donne une erreur de 0,75."""
    original = torch.ones(1, 1, 1, 1)
    sortie = original * 0.25
    assert mesurer_reconstruction(sortie, original)["mae"] == 0.75
    carte = colorer_erreurs(original, sortie, "Carte")
    assert carte[0, 0, 0, 0].item() == 0.75


def test_erreur_rgb():
    """8.4. Un seul canal faux sur trois contribue pour un tiers."""
    rouge = torch.tensor([1., 0., 0.]).reshape(1, 3, 1, 1)
    carte = colorer_erreurs(rouge, torch.zeros_like(rouge), "Carte")
    assert carte[0, 0, 0, 0].item() == pytest.approx(1 / 3)


def test_superposition():
    """8.5. Garder le blanc correct et révéler le blanc manqué en rouge."""
    sortie = torch.tensor([[[[1., 0.]]]])
    rendu = colorer_erreurs(torch.ones_like(sortie), sortie, "Erreurs")
    assert (rendu[0].reshape(3, 2).T * 255).round().tolist() == [
        [255, 255, 255], [255, 100, 100],
    ]


def test_limites_lecture(vue):
    """8.6. À 10 FPS, chaque dixième de seconde avance exactement d’un pas."""
    vue.action("avant")
    assert vue.pas == 0
    vue.action("pause")
    for _ in range(4):
        vue.avancer(0.1)
    assert (vue.episode, vue.pas, vue.pause) == (2, 0, False)
    for _ in range(4):
        vue.avancer(0.1)
    assert (vue.episode, vue.pas, vue.pause) == (2, 3, True)


def test_episode_inexistant(vue):
    """8.7. Préserver la position si le numéro dépasse la partition."""
    vue.action("apres")
    vue.traiter(clic(vue.actions["episode"]))
    vue.traiter(pygame.event.Event(pygame.TEXTINPUT, text="3"))
    with pytest.raises(ValueError, match="entre 1 et 2"):
        vue.traiter(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
    assert (vue.episode, vue.pas) == (1, 1)


def test_cadence_et_progression(vue, ecran):
    """8.9. Les deux lecteurs interprètent les FPS et la progression à l’identique."""
    for nav in (BandeauRelecture(ecran, 42, 10), vue.nav):
        nav.changer_cadence(clic(nav.encadre_cadence))
        nav.changer_cadence(pygame.event.Event(pygame.TEXTINPUT, text="15"))
        nav.changer_cadence(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        assert nav.fps == 15
        assert nav.positionner(clic(nav.barre_progression), 5) == 2


def test_lancement_par_defaut(configuration, ecran):
    """8.10. Lire en pause le test avec le TOML de création sans nouveau modèle."""
    dossier = entrainer(configuration).autoencodeur
    vues = []
    dessiner = Visionneuse.dessiner

    def relever(self, surface):
        """Observer le premier rendu puis demander la fermeture de la fenêtre."""
        dessiner(self, surface)
        vues.append((self.nom, self.split, self.pause))
        pygame.event.post(pygame.event.Event(pygame.QUIT))

    with patch.object(Visionneuse, "dessiner", relever):
        visualiser(configuration)
    assert vues == [("a", "test", True)]
    assert list(dossier.parent.iterdir()) == [dossier]
    assert not pygame.display.get_init()


def test_gain_et_seuil(vue):
    """8.11. Les options de rendu ne modifient pas les mesures des pixels bruts."""
    vue.images = torch.ones_like(vue.images)
    vue.sorties = torch.full_like(vue.images, 0.75)
    vue.cle_vue = None
    vue.actualiser()
    mesures = vue.mesures.copy()
    assert "MAE 0.25000" in mesures[0]
    vue.action("erreurs")
    vue.action("erreurs")
    vue.action("gain")
    vue.actualiser()
    assert vue.gain == 5 and torch.all(vue.rendu[:, 0] == 1)
    assert vue.mesures == mesures
    vue.action("erreurs")
    vue.actualiser()
    assert torch.all(vue.rendu == 1)  # seuil actif par défaut
    vue.action("seuil")
    vue.actualiser()
    assert torch.all(vue.rendu == 0.75)  # sortie brute en gris
    assert vue.mesures == mesures


def test_menus(configuration, ecran):
    """8.12. Remplacer le modèle et la partition sans réécrire le TOML."""
    entrainer(configuration)
    texte = configuration.read_text(encoding="utf-8")
    configuration.write_text(texte.replace('nom = "a"', 'nom = "b"')
                             .replace("graine = 42", "graine = 43"), encoding="utf-8")
    entrainer(configuration)
    avant = configuration.read_bytes()
    vue = Visionneuse(SourceAE(configuration), "a", "test", 1, 10)
    for menu, choix in (("modele", "b"), ("split", "validation")):
        vue.action("apres")
        precedent = vue.sorties
        vue.dessiner(ecran)
        vue.traiter(clic(vue.actions[menu]))
        vue.dessiner(ecran)
        vue.traiter(clic(vue.actions[("choix", choix)]))
        assert not torch.equal(precedent, vue.sorties)
        assert vue.pas == 0 and vue.pause
    assert (vue.nom, vue.split) == ("b", "validation")
    assert vue.donnees.episodes[0]["graine"] == 2
    assert configuration.read_bytes() == avant
