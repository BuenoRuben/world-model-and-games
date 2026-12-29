"""Prédiction d'une image à partir d'un historique et de la commande courante."""

from collections.abc import Callable, Iterator

import torch
from torch import Tensor

from utils.losses import PIXELS, lire_losses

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
        # Remplacées par celles du TOML au début de l'entraînement.
        self._losses = lire_losses({"entrainement": {"loss": "binary_cross_entropy"}})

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
        self._losses = losses = lire_losses(config)
        gel = communs.get("gel_autoencodeur", 1)
        if not self.autoencodeur.fige and (gel > 0 or self.dynamique.fige):
            for bilan in self.autoencodeur.entrainer(
                entrainement, validation, config["autoencodeur"],
                {**communs, "loss": losses.reconstruction}, progression,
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
                entrainement, validation, config["dynamique"],
                {**communs, "loss": losses.prediction}, progression, metrique,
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
        """Additionner les losses dont le lambda n'est pas nul.

        La reconstruction ne compte que si l'AE apprend. La cohérence compare le
        latent prédit, avant le bruit, à celui de la vraie image suivante.
        """
        losses = self._losses
        historique, commandes, cible = batch
        propres = self.autoencodeur.encoder(historique)
        latents = self._bruiter(propres)
        prochain = self.dynamique(latents, commandes)
        prediction = critere(
            self._decoder_prochain(prochain, propres)[:, -1], cible
        )
        suivies = {"train_loss": prediction}
        loss = losses.lambda_prediction * prediction
        if losses.lambda_reconstruction and not self.autoencodeur.fige:
            reconstruction = PIXELS[losses.reconstruction]()(
                self.autoencodeur.decoder(latents), historique
            )
            suivies["train_reconstruction"] = reconstruction
            loss = loss + losses.lambda_reconstruction * reconstruction
        if losses.lambda_consistency:
            coherence = losses.consistency(
                prochain, self._encoder_prochaine(historique, cible)
            )
            suivies["train_consistency"] = coherence
            loss = loss + losses.lambda_consistency * coherence
        return loss, suivies, cible.numel()

    def _encoder_prochaine(self, historique: Tensor, cible: Tensor) -> Tensor:
        """Encoder la vraie suite sans bruit ni dropout.

        En conjoint, un latent décrit une fenêtre : on la décale d'un pas. Le
        gradient passe aussi par cette cible. Détachée, elle fuit devant la
        prédiction, car le même encodeur produit les deux : tous les latents
        dérivent ensemble et le modèle n'apprend plus.
        """
        images = cible
        if self.dynamique.encodage == "conjoint":
            images = torch.cat((historique[:, 1:], cible[:, None]), dim=1)
        mode = self.autoencodeur.training
        self.autoencodeur.eval()
        try:
            return self.autoencodeur.encoder(images)
        finally:
            self.autoencodeur.train(mode)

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
        _, images = self.predire(self.autoencodeur.encoder(historique), commandes)
        return images[:, -1]

    def predire(self, latents: Tensor, commandes: Tensor) -> tuple[Tensor, Tensor]:
        """Renvoyer les latents d'où partir au pas suivant et les images décodées.

        La nouvelle image est la dernière. En conjoint, le latent prédit décrit
        déjà la fenêtre décalée, décodée en entier. En séparé, il remplace celui
        de la plus ancienne image et ne donne qu'une image.
        """
        prochain = self.dynamique(self._bruiter(latents), commandes)
        images = self._decoder_prochain(prochain, latents)
        if self.dynamique.encodage == "separe":
            prochain = torch.cat((latents[:, 1:], prochain[:, None]), dim=1)
        return prochain, images

    def _decoder_prochain(self, prochain: Tensor, propres: Tensor) -> Tensor:
        """Bruiter le latent prédit en entraînement, puis décoder ses images.

        Le résultat garde un axe des images : toute la fenêtre en conjoint, une
        seule en séparé. Le bruit garde l'échelle des latents encodés `propres`,
        car le latent prédit appartient au même espace.
        """
        images = self.autoencodeur.decoder(self._bruiter(prochain, propres))
        return images if self.dynamique.encodage == "conjoint" else images[:, None]
