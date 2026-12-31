"""Comportements communs aux modèles du projet : gel, entraînement, évaluation."""

import math
from collections.abc import Callable, Iterator
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

from utils.losses import PIXELS
from utils.optimisation import creer_optimiseur, creer_scheduler

from .mesures import Mesures


# Reçoit le modèle et la partition de validation. Plus grand = meilleur.
Metrique = Callable[["Modele", object], float]


class Modele(nn.Module):
    """Partager le gel des paramètres et les boucles d'apprentissage.

    Chaque modèle décrit seulement ses batchs (`_batchs`) et les images qu'il
    compare (`_comparaisons`).
    """

    _bruit = 0.0
    _echelle_commune = True
    _generateur_bruit = None

    def _batchs(
        self, dataset, batch_size: int, rng: np.random.Generator | None = None,
    ) -> Iterator[tuple[Tensor, ...]]:
        """Lire les tenseurs utiles au modèle, mélangés si rng est fourni."""
        raise NotImplementedError

    def _comparaisons(
        self, batch: tuple[Tensor, ...], references: bool,
    ) -> dict[str, tuple[Tensor, Tensor]]:
        """Associer à chaque nom une prédiction et sa cible, dont « modele »."""
        raise NotImplementedError

    def _groupes(self, reglages: dict) -> list[dict]:
        """Associer un learning rate aux paramètres à entraîner."""
        parametres = [p for p in self.parameters() if p.requires_grad]
        return [{"params": parametres, "lr": reglages["learning_rate"]}]

    def _perte(
        self, batch: tuple[Tensor, ...], critere: nn.Module,
    ) -> tuple[Tensor, dict[str, Tensor], int]:
        """Renvoyer la loss à minimiser, celles à suivre et le nombre de pixels."""
        prediction, cible = self._comparaisons(batch, False)["modele"]
        loss = critere(prediction, cible)
        return loss, {"train_loss": loss}, cible.numel()

    def _preparer_bruit(self, communs: dict) -> None:
        """Réserver un générateur au bruit, initialisé par la graine d'entraînement.

        Activer le bruit ne change ainsi ni l'initialisation, ni le mélange des
        exemples, ni les tirages du dropout.
        """
        self._bruit = communs.get("bruit_latent", 0)
        self._echelle_commune = communs.get("echelle_bruit", "commune") == "commune"
        self._generateur_bruit = None
        if self._bruit:
            device = next(self.parameters()).device
            self._generateur_bruit = torch.Generator(device)
            self._generateur_bruit.manual_seed(communs["graine"])

    def _bruiter(self, latents: Tensor, reference: Tensor | None = None) -> Tensor:
        """Ajouter un nouveau tirage normal si ce modèle est en mode entraînement.

        `train()` active donc le bruit et `eval()` le coupe, comme le dropout.
        L'écart-type du bruit est une fraction de celui de `reference` (par défaut
        `latents`), mesuré sur tout le batch. L'échelle commune réunit toutes les
        coordonnées et ne favorise aucune direction du latent. Sinon, chacune garde la
        sienne. Le gradient la traverse : agrandir les latents agrandit aussi le bruit
        et ne permet pas de l'éviter.
        """
        if not (self.training and self._bruit):
            return latents
        reference = latents if reference is None else reference
        variance = reference.flatten(0, -2).var(dim=0, correction=0)
        if self._echelle_commune:
            variance = variance.mean()
        # Sans ce terme, des latents tous identiques donneraient un gradient infini.
        ecart_type = (variance + 1e-8).sqrt()
        tirage = torch.randn(
            latents.shape, generator=self._generateur_bruit,
            device=latents.device, dtype=latents.dtype,
        )
        return latents + self._bruit * ecart_type * tirage

    @property
    def fige(self) -> bool:
        """Indiquer si tous les paramètres sont exclus du calcul des gradients."""
        return not any(p.requires_grad for p in self.parameters())

    @fige.setter
    def fige(self, valeur: bool) -> None:
        """Geler en évaluation ou réactiver tout le réseau en entraînement."""
        if not isinstance(valeur, bool):
            raise TypeError("fige attend un booléen")
        if valeur:
            # Un optimiseur peut encore appliquer un gradient du batch précédent.
            self.zero_grad(set_to_none=True)
        self.requires_grad_(not valeur)
        self.train(not valeur)

    def _vers_device(self, batch: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        """Placer un batch sur le périphérique des paramètres."""
        device = next(self.parameters()).device
        return tuple(tenseur.to(device) for tenseur in batch)

    def _validation(self, dataset, batch_size, references):
        """Produire les comparaisons à agréger pour chaque lot."""
        for batch in self._batchs(dataset, batch_size):
            yield self._comparaisons(self._vers_device(batch), references)

    @torch.inference_mode()
    def evaluer(
        self, dataset, batch_size: int, *, references: bool = False,
    ) -> dict[str, dict[str, float | None]]:
        """Mesurer le modèle et ses références sur les mêmes données."""
        device = next(self.parameters()).device
        mesures = {}
        mode = self.training
        self.eval()
        try:
            for comparaisons in self._validation(dataset, batch_size, references):
                for nom, (prediction, cible) in comparaisons.items():
                    mesures.setdefault(nom, Mesures(device)).ajouter(prediction, cible)
        finally:
            self.train(mode)
        if not mesures:
            raise ValueError("Impossible d'évaluer une partition vide")
        return {nom: mesure.moyennes() for nom, mesure in mesures.items()}

    @torch.inference_mode()
    def _noter(self, metrique: Metrique, dataset) -> float:
        """Appeler la métrique en évaluation, donc sans bruit ni dropout."""
        mode = self.training
        self.eval()
        try:
            score = float(metrique(self, dataset))
        finally:
            self.train(mode)
        if not math.isfinite(score):
            raise FloatingPointError(f"Score d'early stopping non fini : {score}")
        return score

    def _entrainer_epoque(
        self, dataset, batch_size: int, optimizer: torch.optim.Optimizer,
        critere: nn.Module, rng: np.random.Generator,
        progression: Callable[[int], None] | None,
    ) -> dict[str, float]:
        """Mettre à jour les poids et pondérer les losses par les pixels traités."""
        self.train()
        sommes, nombre = {}, 0
        for numero, batch in enumerate(self._batchs(dataset, batch_size, rng), 1):
            optimizer.zero_grad(set_to_none=True)
            loss, suivies, pixels = self._perte(self._vers_device(batch), critere)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss non finie au batch {numero}")
            loss.backward()
            optimizer.step()
            for nom, valeur in suivies.items():
                sommes[nom] = sommes.get(nom, 0) + valeur.detach().double() * pixels
            nombre += pixels
            if progression is not None:
                progression(numero)
        if not nombre:
            raise ValueError("La partition d'entraînement est vide")
        return {nom: somme.item() / nombre for nom, somme in sommes.items()}

    def entrainer(
        self, entrainement, validation, reglages: dict, communs: dict,
        progression: Callable[[int], None] | None = None,
        metrique: Metrique | None = None, reprise: bool = False,
    ) -> Iterator[dict]:
        """Produire un bilan initial puis un bilan par époque, sans consulter le test.

        `reglages` est la section du modèle dans le TOML, `communs` la section
        `[entrainement]`. À la fin, le modèle retrouve ses meilleurs poids.
        `metrique` les choisit et guide la patience. Sans elle, ou à score égal,
        la plus petite loss de validation décide. Avec `reprise`, les poids de départ
        ont déjà appris et peuvent rester les meilleurs.
        """
        critere = PIXELS[communs["loss"]]()
        optimizer = creer_optimiseur(reglages, self._groupes(reglages))
        scheduler = creer_scheduler(reglages, optimizer)
        rng = np.random.default_rng(communs["graine"])
        self._preparer_bruit(communs)
        cle_loss = "bce" if communs["loss"] == "binary_cross_entropy" else "mse"
        meilleur = (-math.inf, -math.inf)
        meilleure_validation = None
        meilleure_epoque = 0
        meilleurs_poids = None
        for epoch in range(reglages["epochs"] + 1):
            debut = perf_counter()
            taux, suivies = None, {"train_loss": None}
            if epoch:
                taux = optimizer.param_groups[0]["lr"]
                suivies = self._entrainer_epoque(
                    entrainement, reglages["batch_size"], optimizer, critere, rng,
                    progression,
                )
                if scheduler is not None:
                    scheduler.step()
            mesures = self.evaluer(
                validation, reglages["batch_size"], references=epoch == 0
            )
            score = None if metrique is None else self._noter(metrique, validation)
            # Hors reprise, le bilan initial décrit des poids aléatoires, jamais
            # candidats.
            if epoch or reprise:
                valeur = mesures["modele"][cle_loss]
                if valeur is None or not math.isfinite(valeur):
                    raise FloatingPointError(f"Validation {cle_loss} indisponible")
                candidat = (score or 0.0, -valeur)
                if candidat > meilleur:
                    meilleur, meilleure_epoque = candidat, epoch
                    meilleure_validation = valeur if score is None else score
                    meilleurs_poids = {
                        cle: valeur.detach().clone()
                        for cle, valeur in self.state_dict().items()
                    }
            yield {
                "meilleure_epoque": meilleure_epoque,
                "meilleure_validation": meilleure_validation,
                "score": score,
                "learning_rate": taux,
                "epoch": epoch,
                **suivies,
                "secondes": perf_counter() - debut,
                **mesures,
            }
            if epoch - meilleure_epoque >= reglages["patience"]:
                break
        if meilleurs_poids is not None:
            self.load_state_dict(meilleurs_poids)
