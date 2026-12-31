"""Prédiction d'une image à partir d'un historique et de la commande courante."""

from collections.abc import Callable, Iterator
from itertools import islice

import torch
from torch import Tensor

from utils.config import Gels, lire_gels, lire_longueur_sequence
from utils.losses import PIXELS, lire_losses
from utils.ponderation import calculer_poids, lire_ponderation, uniforme

from .autoencoders import Auto_Encoder, AutoencodeurConvolutif
from .base import Metrique, Modele
from .dynamiques import Dynamique, construire_dynamique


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
        self._gels = Gels(1, 1, 0)
        self._pas_latents = 0
        self._longueur = 1
        self._ponderation = uniforme
        # Remplacées par celles du TOML au début de l'entraînement.
        self._losses = lire_losses({"entrainement": {"loss": "binary_cross_entropy"}})

    @classmethod
    def depuis_config(cls, config: dict, dataset) -> "WorldModel":
        """Initialiser deux réseaux neufs selon les dimensions du dataset préparé."""
        longueur = dataset.longueur_historique
        ae = AutoencodeurConvolutif(
            dataset.forme_image, config["autoencodeur"], longueur
        )
        dynamique = construire_dynamique(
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
        """Entraîner un nouvel AE seul si besoin, puis les parties non gelées ensemble.

        L'encodeur, le décodeur et la dynamique ont chacun leur `gel`, qui multiplie
        leur learning rate par 1 - gel. À 1, la partie est figée. Un réseau reçu figé,
        donc chargé, apprend dès que son gel est inférieur à 1. Un nouvel AE apprend
        d'abord seul, sauf si ses deux gels sont à 0. Si tout est gelé, il n'y a pas
        de phase commune.

        `metrique` choisit l'époque gardée pour la dynamique. L'AE appris seul ne
        peut rien simuler et garde toujours la loss.

        Chaque bilan est accompagné du nom du composant, pour que l'appelant
        sauvegarde ses poids au moment où ils sont les meilleurs.
        """
        communs = config["entrainement"]
        self._losses = losses = lire_losses(config)
        self._pas_latents = communs.get("pas_latents", 0)
        self._longueur = lire_longueur_sequence(communs)
        self._ponderation = lire_ponderation(communs)
        self._gels = gels = lire_gels(config)
        # Les réseaux chargés arrivent figés.
        reprise = self.autoencodeur.fige and self.dynamique.fige
        if not self.autoencodeur.fige and max(gels[:2]) > 0:
            for bilan in self.autoencodeur.entrainer(
                entrainement, validation, config["autoencodeur"],
                {**communs, "loss": losses.reconstruction}, progression,
            ):
                yield "autoencodeur", bilan
            self.autoencodeur.fige = True
        if min(gels) < 1:
            # Même figé, l'AE est traversé par le gradient de la dynamique.
            self.autoencodeur.figer_parties(gels.encodeur == 1, gels.decodeur == 1)
            self.dynamique.fige = gels.dynamique == 1
            self._taux_autoencodeur = config["autoencodeur"].get("learning_rate", 0)
            if self.dynamique.moyenne_latents is not None and not reprise:
                self._statistiques(entrainement, config["dynamique"]["batch_size"])
            for bilan in super().entrainer(
                entrainement, validation, config["dynamique"],
                {**communs, "loss": losses.prediction}, progression, metrique, reprise,
            ):
                yield "dynamique", bilan
            self.autoencodeur.fige = True

    @torch.no_grad()
    def _statistiques(self, dataset, batch_size):
        """Combiner les variances des lots du train sans stocker tous les latents."""
        ae, dynamique = self.autoencodeur, self.dynamique
        mode = ae.training
        ae.eval()
        nombre = 0
        device = dynamique.moyenne_latents.device
        try:
            for images in dataset.batchs_historiques(batch_size):
                if dynamique.encodage == "separe":
                    # Chaque instant réel compte une fois, même au début de la partie.
                    images = images[:, -1:]
                z = ae.encoder(images.to(device)).flatten(0, -2).double()
                variance, centre = torch.var_mean(z, dim=0, correction=0)
                n = len(z)
                if nombre == 0:
                    moyenne, somme = centre, variance * n
                else:
                    delta = centre - moyenne
                    somme += variance * n + delta.square() * (nombre * n / (nombre + n))
                    moyenne += delta * (n / (nombre + n))
                nombre += n
        finally:
            ae.train(mode)
        if not nombre:
            raise ValueError("Normalisation impossible sur un entraînement vide")
        dynamique.moyenne_latents.copy_(moyenne)
        dynamique.ecart_latents.copy_((somme / nombre).sqrt().clamp_min(1e-6))

    def _entrainer_epoque(self, dataset, batch_size, *args, **kwargs):
        """Actualiser les statistiques avant de valider et sauvegarder le nouvel AE."""
        bilan = super()._entrainer_epoque(dataset, batch_size, *args, **kwargs)
        if self.dynamique.moyenne_latents is not None and self._gels.encodeur < 1:
            self._statistiques(dataset, batch_size)
        return bilan

    def _groupes(self, reglages):
        """Ralentir chaque partie par son learning rate et omettre les parties figées.

        Réduire les gradients n'aurait presque aucun effet avec Adam, qui les
        normalise.
        """
        parties = (
            (self.dynamique, reglages["learning_rate"], self._gels.dynamique),
            (self.autoencodeur.encodeur, self._taux_autoencodeur, self._gels.encodeur),
            (self.autoencodeur.decodeur, self._taux_autoencodeur, self._gels.decodeur),
        )
        return [{"params": list(partie.parameters()), "lr": taux * (1 - gel)}
                for partie, taux, gel in parties if gel < 1]

    def _perte(self, batch, critere):
        """Additionner les losses dont le lambda n'est pas nul.

        Un batch peut contenir plusieurs pas. La dynamique garde sa mémoire de l'un à
        l'autre et repart de ses propres latents, sauf tous les `pas_latents` + 1 pas,
        où elle repart de ceux des vraies images. La prédiction comme la cohérence
        sont des moyennes de tous les pas, pondérées par `poids_pas`. La
        reconstruction porte sur les images de départ et ne compte que si l'AE
        apprend. La cohérence compare le latent prédit, avant le bruit, à celui de la
        vraie image suivante.
        """
        losses = self._losses
        historique, commandes, cibles = batch
        if commandes.dim() == 2:
            commandes, cibles = commandes[:, None], cibles[:, None]
        nombre, pas = commandes.shape[:2]
        fenetres = self._fenetres(historique, cibles)
        # Une seule séquence n'a pas d'écart-type ni assez d'images à reconstruire :
        # utiliser alors toutes les vraies fenêtres de la partie.
        departs = historique
        if nombre == 1 and pas > 1:
            departs = fenetres[0, :-1]
        propres = self.autoencodeur.encoder(departs)
        bruites = self._bruiter(propres)

        latents, entree, prochains = propres[:nombre], bruites[:nombre], []
        cycle = pas if self._pas_latents == -1 else self._pas_latents + 1
        reels = self._encoder_departs(historique, cibles) if pas > cycle else None
        memoire, ouvertures = None, []
        for i in range(pas):
            if i:
                if i % cycle == 0:
                    latents = reels[:, i]
                entree = self._bruiter(latents, propres)
            prochain, memoire = self.dynamique.avancer(
                entree, commandes[:, i], memoire
            )
            prochains.append(prochain)
            if self.dynamique.a_des_portes:
                ouvertures.append(self.dynamique.ouvertures)
            latents = self._glisser(latents, prochain)
        prochains = torch.stack(prochains, dim=1)

        images = self._decoder_prochain(prochains, propres)
        if losses.fenetre_prediction and self.dynamique.encodage == "conjoint":
            vraies = fenetres[:, 1:]
        else:
            images, vraies = images[:, :, -1], cibles
        poids = calculer_poids(self._ponderation, pas).to(images)
        prediction = poids @ torch.stack(
            [critere(images[:, i], vraies[:, i]) for i in range(pas)]
        )
        suivies = {"train_loss": prediction}
        loss = losses.lambda_prediction * prediction
        if losses.lambda_reconstruction and not self.autoencodeur.fige:
            reconstruction = PIXELS[losses.reconstruction]()(
                self.autoencodeur.decoder(bruites), departs
            )
            suivies["train_reconstruction"] = reconstruction
            loss = loss + losses.lambda_reconstruction * reconstruction
        if losses.lambda_consistency:
            ecarts = losses.consistency(
                prochains.flatten(0, 1),
                self._encoder_prochaines(historique, cibles).flatten(0, 1),
            )
            if ecarts.dim() == 0 or len(ecarts) != nombre * pas:
                raise ValueError("La fonction de losses.consistency doit renvoyer un "
                                 "écart par exemple, sans moyenne : retirer .mean()")
            ecarts = ecarts.unflatten(0, (nombre, pas))
            coherence = poids @ torch.stack([ecarts[:, i].mean() for i in range(pas)])
            suivies["train_consistency"] = coherence
            loss = loss + losses.lambda_consistency * coherence
        if ouvertures:
            # Part de portes ouvertes, suivie même si elle n'est pas pénalisée.
            portes = torch.cat(ouvertures, dim=1).mean()
            suivies["train_portes"] = portes
            loss = loss + losses.lambda_portes * portes
        return loss, suivies, cibles.numel()

    @staticmethod
    def _fenetres(historique: Tensor, cibles: Tensor) -> Tensor:
        """Donner la vraie fenêtre de départ puis celle qui suit chaque pas."""
        images = torch.cat((historique, cibles), dim=1)
        return images.unfold(1, historique.shape[1], 1).movedim(-1, 2)

    def _encoder_departs(self, historique: Tensor, cibles: Tensor) -> Tensor:
        """Donner les latents de la vraie fenêtre lue à chaque pas."""
        if self.dynamique.encodage == "conjoint":
            return self.autoencodeur.encoder(self._fenetres(historique, cibles))
        # Encoder chaque image une seule fois, puis former les fenêtres.
        latents = self.autoencodeur.encoder(torch.cat((historique, cibles), dim=1))
        return latents.unfold(1, historique.shape[1], 1).movedim(-1, 2)

    def _encoder_prochaines(self, historique: Tensor, cibles: Tensor) -> Tensor:
        """Encoder les vraies images qui suivent, sans bruit ni dropout.

        En conjoint, un latent décrit une fenêtre : on la décale à chaque pas. Le
        gradient passe aussi par cette cible. Détachée, elle fuit devant la
        prédiction, car le même encodeur produit les deux : tous les latents
        dérivent ensemble et le modèle n'apprend plus.
        """
        images = cibles
        if self.dynamique.encodage == "conjoint":
            images = self._fenetres(historique, cibles)[:, 1:]
        mode = self.autoencodeur.training
        self.autoencodeur.eval()
        try:
            return self.autoencodeur.encoder(images)
        finally:
            self.autoencodeur.train(mode)

    def _batchs(self, dataset, batch_size, rng=None):
        """Lire des séquences en entraînement, un seul pas en évaluation."""
        if rng is None or self._longueur == 1:
            return dataset.batchs_transitions(batch_size, rng)
        return dataset.batchs_sequences(batch_size, self._longueur, rng)

    def _validation(self, dataset, batch_size, references):
        """Avancer sur les observations réelles, avec une mémoire par épisode."""
        if not (getattr(self.dynamique, "a_une_memoire", False)
                or getattr(self.dynamique, "garde_contexte", False)):
            yield from super()._validation(dataset, batch_size, references)
            return
        episodes = iter(dataset.batchs_sequences(-1, -1))
        taille = 1 if batch_size == -1 else batch_size
        while parties := list(islice(episodes, taille)):
            # Les parties terminées quittent la fin du lot, sans permuter les états.
            parties.sort(key=lambda partie: partie[1].size(1), reverse=True)
            historique = torch.cat([p[0] for p in parties])
            commandes, cibles = (
                torch.nn.utils.rnn.pad_sequence([p[i][0] for p in parties])
                for i in (1, 2)
            )
            historique, commandes, cibles = self._vers_device(
                (historique, commandes, cibles)
            )
            memoire = None
            for pas in range(len(commandes)):
                n = sum(p[1].size(1) > pas for p in parties)
                historique = historique[:n]
                cible = cibles[pas, :n]
                _, images, memoire = self.predire(
                    self.autoencodeur.encoder(historique), commandes[pas, :n],
                    None if memoire is None else memoire[:n],
                )
                yield self._comparer(images[:, -1], historique, cible, references)
                historique = torch.cat((historique[:, 1:], cible[:, None]), dim=1)

    def _comparaisons(self, batch, references):
        """Comparer la prédiction à la nouvelle image réelle et à deux repères."""
        historique, commandes, cible = batch
        prediction = self(historique, commandes)
        return self._comparer(prediction, historique, cible, references)

    def _comparer(self, prediction, historique, cible, references):
        """Garder les mêmes repères en validation chronologique et indépendante."""
        comparaisons = {"modele": (prediction, cible)}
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
        _, images, _ = self.predire(self.autoencodeur.encoder(historique), commandes)
        return images[:, -1]

    def predire(
        self, latents: Tensor, commandes: Tensor, memoire: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Donner les latents et la mémoire du pas suivant, et les images décodées.

        La nouvelle image est la dernière. En conjoint, le latent prédit décrit
        déjà la fenêtre décalée, décodée en entier. En séparé, il remplace celui
        de la plus ancienne image et ne donne qu'une image.
        """
        prochain, memoire = self.dynamique.avancer(
            self._bruiter(latents), commandes, memoire
        )
        images = self._decoder_prochain(prochain, latents)
        return self._glisser(latents, prochain), images, memoire

    def _glisser(self, latents: Tensor, prochain: Tensor) -> Tensor:
        """Donner les latents d'où partir après une prédiction."""
        if self.dynamique.encodage == "conjoint":
            return prochain
        return torch.cat((latents[:, 1:], prochain[:, None]), dim=1)

    def _decoder_prochain(self, prochain: Tensor, propres: Tensor) -> Tensor:
        """Bruiter des latents prédits en entraînement, puis décoder leurs images.

        Le résultat garde un axe des images : toute la fenêtre en conjoint, une
        seule en séparé. Le bruit garde l'échelle des latents encodés `propres`,
        car le latent prédit appartient au même espace.
        """
        images = self.autoencodeur.decoder(self._bruiter(prochain, propres))
        return images if self.dynamique.encodage == "conjoint" else images.unsqueeze(-4)
