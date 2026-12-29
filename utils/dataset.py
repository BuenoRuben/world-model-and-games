"""Partitionner les épisodes complets avant de construire les historiques."""

import math
from bisect import bisect_right
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from random import Random
from itertools import accumulate

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.clavier import touches_nommees
from utils.enregistrement import charger
from utils.formats import lire_partitions


PARTITIONS = ("entrainement", "validation", "test")


def repartir_episodes(episodes: list[dict], fractions: dict, graine: int) -> dict:
    """Répartir les épisodes en gardant les graines répétées dans un seul groupe."""
    if not episodes:
        raise ValueError("La collecte ne contient aucun épisode")
    if len({ligne["fichier"] for ligne in episodes}) != len(episodes):
        raise ValueError("La collecte contient des fichiers d'épisode dupliqués")
    if len(episodes) <= 2:
        return {"entrainement": list(episodes), "validation": [], "test": []}
    par_graine = {}
    for ligne in episodes:
        par_graine.setdefault(ligne["graine"], []).append(ligne)
    groupes = list(par_graine.values())
    Random(graine).shuffle(groupes)
    lignes = [ligne for groupe in groupes for ligne in groupe]
    quotas = [len(lignes) * fractions[f"fraction_{split}"] for split in PARTITIONS]
    tailles = [math.floor(quota) for quota in quotas]
    ordre = sorted(
        range(len(PARTITIONS)), key=lambda i: quotas[i] - tailles[i], reverse=True
    )
    for i in ordre[:len(lignes) - sum(tailles)]:
        tailles[i] += 1
    resultat = {}
    frontieres = [0, *accumulate(len(groupe) for groupe in groupes)]
    debut = cible = 0
    for split, taille in zip(PARTITIONS, tailles, strict=True):
        cible += taille
        # Choisir la frontière de groupe la plus proche de la taille souhaitée.
        # À distance égale, garder la première frontière.
        fin = min(frontieres, key=lambda frontiere: abs(frontiere - cible))
        resultat[split] = lignes[debut:fin]
        debut = fin
    return resultat


def vocabulaire_clavier(episodes: list[dict]) -> list[str]:
    """Définir un ordre stable, avec toutes les touches nommées et observées."""
    touches = touches_nommees()
    for ligne in episodes:
        touches.update(ligne["comptes_touches"])
    return sorted(touches)


def encoder_commandes(commandes: list[list[str]], vocabulaire: list[str]) -> np.ndarray:
    """Conserver les pressions simultanées dans un tableau booléen fixe."""
    correspondance = {touche: colonne for colonne, touche in enumerate(vocabulaire)}
    encode = np.zeros((len(commandes), len(vocabulaire)), dtype=np.bool_)
    for pas, touches in enumerate(commandes):
        for touche in touches:
            encode[pas, correspondance[touche]] = True
    return encode


def preparer_commandes(collecte: Path, dossier: Path, episodes: list[dict],
                       nom_jeu: str) -> dict:
    """Écrire les commandes compressées et les caractéristiques visuelles."""
    vocabulaire = vocabulaire_clavier(episodes)
    sortie = dossier / "commandes"
    sortie.mkdir()
    module = import_module(f"environments.{nom_jeu}.jeu")
    reglages = None
    for ligne in episodes:
        match = charger(collecte / ligne["fichier"], inclure_images=False)
        if (match.jeu != nom_jeu or match.graine != ligne["graine"]
                or len(match.commandes) != ligne["transitions"]):
            raise ValueError(f"Enregistrement incompatible : {ligne['fichier']}")
        if reglages is None:
            reglages = match.reglages
            jeu = module.creer_jeu(reglages, match.graine)
        elif match.reglages != reglages:
            raise ValueError("La collecte mélange des réglages de jeu différents")
        commandes = encoder_commandes(match.commandes, vocabulaire)
        np.savez_compressed(sortie / ligne["fichier"], commandes=commandes)
    return {
        "touches": vocabulaire,
        "forme_image": [jeu.canaux, jeu.hauteur, jeu.largeur],
        "pixel_min": jeu.pixel_min,
        "pixel_max": jeu.pixel_max,
    }


def _decouper(nombre: int, batch_size: int, remplis: int) -> Iterator[slice]:
    """Compléter d'abord le batch entamé, puis découper en batchs entiers."""
    debut = 0
    fin = batch_size - remplis
    while debut < nombre:
        yield slice(debut, min(fin, nombre))
        debut, fin = fin, fin + batch_size


class DatasetEpisodes(Dataset):
    """Fournir un historique, la commande courante et l'image suivante."""

    def __init__(self, dossier: Path, split: str, episodes_melanges: int = 1):
        """Lire les indices sans décompresser les épisodes.

        `episodes_melanges` fixe combien d'épisodes de cette partition sont chargés
        et mélangés ensemble. Il ne sert que si l'ordre est aléatoire.
        """
        self.dossier = Path(dossier)
        self.episodes_melanges = episodes_melanges
        (metadonnees, self.dossier_commandes,
         self.cle_commandes) = lire_partitions(self.dossier)
        self.collecte = self.dossier / metadonnees["collecte"]
        self.jeu = metadonnees.get("jeu")
        self.longueur_historique = metadonnees["longueur_historique"]
        self.vocabulaire = metadonnees["touches"]
        self.forme_image = tuple(metadonnees["forme_image"])
        self.pixel_min = metadonnees["pixel_min"]
        self.pixel_max = metadonnees["pixel_max"]
        self.episodes = metadonnees["partitions"][split]
        self.fins = list(accumulate(ligne["transitions"] for ligne in self.episodes))
        self.episode_en_cache = None
        self.images = None
        self.commandes = None

    def __len__(self) -> int:
        """Compter toutes les transitions, y compris au début et à la fin."""
        return self.fins[-1] if self.fins else 0

    def _lire_images(self, episode: int) -> np.ndarray:
        """Lire ou rejouer un match sans charger l'archive des commandes encodées."""
        ligne = self.episodes[episode]
        chemin = self.collecte / ligne["fichier"]
        match = charger(chemin)
        images = match.rendre()
        if (match.graine != ligne["graine"]
                or images.shape != (ligne["transitions"] + 1, *self.forme_image)
                or images.dtype != np.uint8):
            raise ValueError(f"Dimensions ou types inattendus : {chemin}")
        return images

    def _lire_commandes(self, episode: int) -> np.ndarray:
        """Lire les commandes d'un match et vérifier leurs dimensions."""
        ligne = self.episodes[episode]
        with np.load(self.dossier / self.dossier_commandes / ligne["fichier"],
                     allow_pickle=False) as archive:
            commandes = archive[self.cle_commandes]
        if (commandes.shape != (ligne["transitions"], len(self.vocabulaire))
                or commandes.dtype != np.bool_):
            raise ValueError(f"Dimensions ou types inattendus : {ligne['fichier']}")
        return commandes

    def lire_episode(self, episode: int) -> tuple[np.ndarray, list[list[str]]]:
        """Renvoyer les images uint8 d'un match et les touches de chaque pas."""
        touches = [[self.vocabulaire[i] for i in np.flatnonzero(commande)]
                   for commande in self._lire_commandes(episode)]
        return self._lire_images(episode), touches

    def _charger_episode(self, episode: int) -> None:
        """Remplacer le seul épisode en mémoire."""
        if self.episode_en_cache == episode:
            return
        self.episode_en_cache = self.images = self.commandes = None
        images = self._lire_images(episode)
        self.images, self.commandes = images, self._lire_commandes(episode)
        self.episode_en_cache = episode

    def _normaliser(self, images: np.ndarray) -> torch.Tensor:
        """Convertir les pixels dans [0, 1] à partir de la plage du jeu."""
        return ((torch.from_numpy(images).float() - self.pixel_min)
                / (self.pixel_max - self.pixel_min))

    def _indices(self, pas: np.ndarray) -> np.ndarray:
        """Compléter à gauche avec l'image initiale, même au début d'un batch."""
        offsets = np.arange(1 - self.longueur_historique, 1)
        return np.maximum(0, pas[..., None] + offsets)

    def historiques_episode(self, episode: int) -> torch.Tensor:
        """Partager les pixels des fenêtres successives, sans la cible finale."""
        images = self._normaliser(self._lire_images(episode)[:-1])
        taille = self.longueur_historique
        indices = self._indices(np.asarray(0))[:-1]
        images = torch.cat((images[indices], images))
        return images.unfold(0, taille, 1).movedim(-1, 1)

    def batchs_historiques(
        self, batch_size: int, rng: np.random.Generator | None = None,
    ) -> Iterator[torch.Tensor]:
        """Fournir les historiques seuls, sans lire les commandes."""
        for historique, in self._parcourir(batch_size, rng, transitions=False):
            yield historique

    def batchs_transitions(
        self, batch_size: int, rng: np.random.Generator | None = None,
    ) -> Iterator[tuple[torch.Tensor, ...]]:
        """Fournir les historiques, commandes courantes et images suivantes."""
        yield from self._parcourir(batch_size, rng, transitions=True)

    def _parcourir(
        self, batch_size: int, rng: np.random.Generator | None, *, transitions: bool,
    ) -> Iterator[tuple[torch.Tensor, ...]]:
        """Mélanger épisodes puis transitions si un générateur est fourni.

        Les épisodes sont tirés par groupes de `episodes_melanges`. Les transitions
        d'un groupe sont toutes mélangées entre elles avant de passer au suivant.
        """
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size doit être un entier positif")
        episodes = np.arange(len(self.episodes))
        taille_groupe = 1
        if rng is not None:
            rng.shuffle(episodes)
            taille_groupe = self.episodes_melanges
        # Seul le batch incomplet passe d'un groupe au suivant. Les indices
        # d'un historique sont toujours calculés dans son épisode d'origine.
        historiques = np.empty(
            (batch_size, self.longueur_historique, *self.forme_image), dtype=np.uint8
        )
        if transitions:
            commandes = np.empty((batch_size, len(self.vocabulaire)), dtype=np.bool_)
            cibles = np.empty((batch_size, *self.forme_image), dtype=np.uint8)

        def lot(taille: int) -> tuple[torch.Tensor, ...]:
            """Convertir les exemples remplis pour le modèle."""
            historique = self._normaliser(historiques[:taille])
            if not transitions:
                return (historique,)
            # Copier les commandes, le tampon étant réutilisé au batch suivant.
            commande = torch.from_numpy(commandes[:taille].astype(np.float32))
            return historique, commande, self._normaliser(cibles[:taille])

        remplis = 0
        for debut_groupe in range(0, len(episodes), taille_groupe):
            groupe = episodes[debut_groupe:debut_groupe + taille_groupe]
            series = [self._lire_images(episode) for episode in groupe]
            longueurs = [len(serie) - 1 for serie in series]
            # Position de la première image de l'épisode de chaque transition.
            premieres = np.repeat(
                np.cumsum([0, *(n + 1 for n in longueurs[:-1])]), longueurs
            )
            pas = np.concatenate([np.arange(n) for n in longueurs])
            images = np.concatenate(series)
            del series
            if transitions:
                touches = np.concatenate([self._lire_commandes(e) for e in groupe])
            ordre = np.arange(len(pas))
            if rng is not None:
                rng.shuffle(ordre)
            for tranche in _decouper(len(ordre), batch_size, remplis):
                choisis = ordre[tranche]
                fin = remplis + len(choisis)
                debuts = premieres[choisis]
                historiques[remplis:fin] = images[
                    debuts[:, None] + self._indices(pas[choisis])
                ]
                if transitions:
                    commandes[remplis:fin] = touches[choisis]
                    cibles[remplis:fin] = images[debuts + pas[choisis] + 1]
                remplis = fin
                if remplis == batch_size:
                    yield lot(remplis)
                    remplis = 0
            del images
        if remplis:
            yield lot(remplis)

    def __getitem__(self, indice: int) -> tuple[torch.Tensor, ...]:
        """Produire F[t-H+1:t+1], A[t] et F[t+1] dans le même épisode."""
        if indice < 0:
            indice += len(self)
        if not 0 <= indice < len(self):
            raise IndexError(indice)
        episode = bisect_right(self.fins, indice)
        pas = indice - (self.fins[episode - 1] if episode else 0)
        self._charger_episode(episode)
        indices = self._indices(np.asarray(pas))
        historique = self._normaliser(self.images[indices])
        commande = torch.from_numpy(self.commandes[pas]).float()
        cible = self._normaliser(self.images[pas + 1])
        return historique, commande, cible
