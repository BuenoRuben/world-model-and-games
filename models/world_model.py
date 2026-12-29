"""Prédiction d'une image à partir d'un historique et de la commande courante."""

from collections.abc import Callable, Iterator

import torch
from torch import Tensor

from .autoencoders import Auto_Encoder, AutoencodeurConvolutif
from .base import Metrique, Modele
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
        self._taux_autoencodeur = 0.0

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
        """Maintenir les composants figés en mode évaluation.

        Le bruit suit le mode du world model : un AE figé reçoit quand même du
        bruit sur ses latents pendant l'entraînement de la dynamique.
        """
        super().train(mode)
        if mode:
            for composant in (self.autoencodeur, self.dynamique):
                if composant.fige:
                    composant.eval()
        return self

    def entrainer(
        self, entrainement, validation, config: dict,
        progression: Callable[[int], None] | None = None,
        metrique: Metrique | None = None,
    ) -> Iterator[tuple[str, dict]]:
        """Entraîner chaque composant non figé, l'AE puis la dynamique.

        `entrainement.gel_autoencodeur` règle la phase de la dynamique. À 1,
        l'AE est figé. En dessous, il apprend avec elle et son learning rate
        est multiplié par 1 - gel. À 0, un nouvel AE n'est pas entraîné seul
        avant. Un AE reçu figé est donc adapté dès que le gel est inférieur à 1.

        `metrique` choisit l'époque gardée pour la dynamique. L'AE appris seul ne
        peut rien simuler et garde toujours la loss.

        Chaque bilan est accompagné du nom du composant, pour que l'appelant
        sauvegarde ses poids au moment où ils sont les meilleurs.
        """
        communs = config["entrainement"]
        gel = communs.get("gel_autoencodeur", 1)
        if not self.autoencodeur.fige and (gel > 0 or self.dynamique.fige):
            for bilan in self.autoencodeur.entrainer(
                entrainement, validation, config["autoencodeur"], communs, progression
            ):
                yield "autoencodeur", bilan
            self.autoencodeur.fige = True
        if not self.dynamique.fige:
            # Même figé, l'AE est traversé par le gradient de la dynamique.
            self.autoencodeur.fige = gel == 1
            if gel < 1:
                taux = config["autoencodeur"]["learning_rate"]
                self._taux_autoencodeur = taux * (1 - gel)
            for bilan in super().entrainer(
                entrainement, validation, config["dynamique"], communs, progression,
                metrique,
            ):
                yield "dynamique", bilan
            self.autoencodeur.fige = True

    def _groupes(self, reglages):
        """Ralentir l'AE par son learning rate.

        Réduire ses gradients n'aurait presque aucun effet avec Adam, qui
        les normalise.
        """
        groupes = [{"params": list(self.dynamique.parameters()),
                    "lr": reglages["learning_rate"]}]
        if not self.autoencodeur.fige:
            groupes.append({"params": list(self.autoencodeur.parameters()),
                            "lr": self._taux_autoencodeur})
        return groupes

    def _perte(self, batch, critere):
        """Garder la reconstruction dans la loss quand l'AE change aussi."""
        historique, commandes, cible = batch
        propres = self.autoencodeur.encoder(historique)
        latents = self._bruiter(propres)
        prediction = critere(self._predire(latents, commandes, propres), cible)
        loss = prediction
        if not self.autoencodeur.fige:
            loss = prediction + critere(self.autoencodeur.decoder(latents), historique)
        return loss, prediction, cible.numel()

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
        propres = self.autoencodeur.encoder(historique)
        return self._predire(self._bruiter(propres), commandes, propres)

    def _predire(self, latents: Tensor, commandes: Tensor, propres: Tensor) -> Tensor:
        """Prédire le prochain latent, le bruiter en entraînement, puis le décoder.

        Le bruit garde l'échelle des latents encodés `propres`, car le latent
        prédit appartient au même espace.
        """
        prochain = self._bruiter(self.dynamique(latents, commandes), propres)
        images = self.autoencodeur.decoder(prochain)
        return images[:, -1] if self.dynamique.encodage == "conjoint" else images
