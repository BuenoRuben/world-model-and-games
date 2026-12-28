"""Prédiction d'une image à partir d'un historique et de la commande courante."""

from collections.abc import Callable, Iterator

import torch
from torch import Tensor

from .autoencoders import Auto_Encoder, AutoencodeurConvolutif
from .base import Modele
from .dynamiques import MLP, Dynamique


class WorldModel(Modele):
    """Assembler deux réseaux compatibles sans modifier leurs poids ni leur gel."""

    def __init__(self, autoencodeur: Auto_Encoder, dynamique: Dynamique):
        """Vérifier le contrat des latents avant la première prédiction."""
        super().__init__()
        if not isinstance(autoencodeur, Auto_Encoder):
            raise TypeError("autoencodeur doit hériter de Auto_Encoder")
        if not isinstance(dynamique, Dynamique):
            raise TypeError("dynamique doit hériter de Dynamique")
        if autoencodeur.dimension_latente != dynamique.dimension_latente:
            raise ValueError("Dimensions latentes incompatibles")
        if autoencodeur.encodage != dynamique.encodage:
            raise ValueError("Encodages incompatibles")
        if (dynamique.encodage == "conjoint"
                and autoencodeur.forme_entree[0] != dynamique.longueur_historique):
            raise ValueError("Longueurs d'historique incompatibles")
        self.autoencodeur = autoencodeur
        self.dynamique = dynamique

    @classmethod
    def depuis_config(cls, config: dict, dataset) -> "WorldModel":
        """Initialiser deux réseaux neufs selon les dimensions du dataset préparé."""
        longueur = dataset.longueur_historique
        ae = AutoencodeurConvolutif(
            dataset.forme_image, config["autoencodeur"], longueur
        )
        dynamique = MLP(
            ae.dimension_latente, longueur, len(dataset.vocabulaire),
            ae.encodage, config["dynamique"],
        )
        return cls(ae, dynamique)

    def train(self, mode: bool = True) -> "WorldModel":
        """Maintenir les composants figés en mode évaluation."""
        super().train(mode)
        if mode:
            for composant in (self.autoencodeur, self.dynamique):
                if composant.fige:
                    composant.eval()
        return self

    def entrainer(
        self, entrainement, validation, config: dict,
        progression: Callable[[int], None] | None = None,
    ) -> Iterator[tuple[str, dict]]:
        """Entraîner chaque composant non figé, l'AE puis la dynamique.

        Chaque bilan est accompagné du nom du composant, pour que l'appelant
        sauvegarde ses poids au moment où ils sont les meilleurs.
        """
        communs = config["entrainement"]
        if not self.autoencodeur.fige:
            for bilan in self.autoencodeur.entrainer(
                entrainement, validation, config["autoencodeur"], communs, progression
            ):
                yield "autoencodeur", bilan
            self.autoencodeur.fige = True
        if not self.dynamique.fige:
            # L'AE figé est traversé par le gradient, seule la dynamique change.
            for bilan in super().entrainer(
                entrainement, validation, config["dynamique"], communs, progression
            ):
                yield "dynamique", bilan

    def _batchs(self, dataset, batch_size, rng=None):
        """Lire les transitions complètes."""
        return dataset.batchs_transitions(batch_size, rng)

    def _comparaisons(self, batch, references):
        """Comparer la prédiction à la nouvelle image réelle et à deux repères."""
        historique, commandes, cible = batch
        comparaisons = {"modele": (self(historique, commandes), cible)}
        if references:
            comparaisons["copie"] = (historique[:, -1], cible)
            # La fenêtre décalée d'un pas convient aux deux modes d'encodage.
            fenetre = torch.cat((historique[:, 1:], cible[:, None]), dim=1)
            reconstruction = self.autoencodeur(fenetre)[:, -1]
            comparaisons["autoencodeur"] = (reconstruction, cible)
        return comparaisons

    def forward(self, historique: Tensor, commandes: Tensor) -> Tensor:
        """Décoder la nouvelle image sans arrondi et sans couper le gradient."""
        forme = (self.dynamique.longueur_historique, *self.autoencodeur.forme_image)
        if historique.shape[1:] != forme:
            raise ValueError(f"Historique attendu par exemple : {forme}")
        latents = self.autoencodeur.encoder(historique)
        prediction = self.dynamique(latents, commandes)
        images = self.autoencodeur.decoder(prediction)
        return images[:, -1] if self.dynamique.encodage == "conjoint" else images
