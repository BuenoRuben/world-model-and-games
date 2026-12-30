"""Modèles à mémoire : les touches en entrée, les images en sortie."""

from abc import ABC, abstractmethod
from math import prod

import torch
from torch import Tensor, nn

from models.base import Modele
from models.denses import reseau_dense
from utils.custom import charger_fonction


class ModeleSequence(Modele, ABC):
    """Dessiner une partie entière à partir de ses touches, sans voir d'image.

    La mémoire part d'un état appris, le même pour toutes les parties. Le décodeur
    dessine une image à partir de chaque mémoire. Une architecture code seulement
    `avancer`.
    """

    def __init__(self, forme_image: tuple[int, int, int], nombre_commandes: int,
                 decodeur: dict, dimension_memoire: int = 2):
        """Créer l'état de départ et le décodeur de la section sequence.decodeur."""
        super().__init__()
        if type(dimension_memoire) is not int or dimension_memoire < 1:
            raise ValueError("dimension_memoire doit être un entier positif")
        self.forme_image = tuple(forme_image)
        self.nombre_commandes = nombre_commandes
        self.dimension_memoire = dimension_memoire
        self.depart = nn.Parameter(0.1 * torch.randn(dimension_memoire))
        self.decodeur = reseau_dense(
            dimension_memoire, prod(self.forme_image), decodeur,
            "sequence.decodeur", activation_sortie="sigmoid",
        )

    @abstractmethod
    def avancer(self, memoire: Tensor, commandes: Tensor) -> Tensor:
        """Donner la mémoire après chaque touche.

        `memoire` a la forme (B, D) et `commandes` (B, T, touches). La sortie a la
        forme (B, T, D). Avec T = 1, on avance d'un seul pas, comme en jouant.
        """

    def memoires(self, commandes: Tensor) -> Tensor:
        """Partir de l'état appris et renvoyer T + 1 mémoires pour T touches."""
        if commandes.ndim != 3 or commandes.shape[-1] != self.nombre_commandes:
            raise ValueError("Commandes attendues : (parties, pas, "
                             f"{self.nombre_commandes} touches)")
        depart = self.depart.expand(len(commandes), -1)
        return torch.cat((depart[:, None], self.avancer(depart, commandes)), dim=1)

    def decoder(self, memoires: Tensor) -> Tensor:
        """Dessiner une image par mémoire, quels que soient les premiers axes."""
        return self.decodeur(memoires).unflatten(-1, self.forme_image)

    def forward(self, commandes: Tensor) -> Tensor:
        """Dessiner les T + 1 images d'une partie, image de départ comprise."""
        return self.decoder(self.memoires(commandes))

    def _batchs(self, dataset, batch_size, rng=None):
        """Lire des parties entières."""
        return dataset.batchs_parties(batch_size, rng)

    def _comparaisons(self, batch, references):
        """Comparer toutes les images de chaque partie."""
        commandes, images = batch
        return {"modele": (self(commandes), images)}


def creer_sequence(config: dict, forme_image: tuple[int, int, int],
                   nombre_commandes: int) -> ModeleSequence:
    """Construire la classe et ses paramètres choisis dans la section [sequence]."""
    chemin = config.get("classe")
    classe = charger_fonction(chemin)
    if not isinstance(classe, type) or not issubclass(classe, ModeleSequence):
        raise ValueError(f"sequence.classe : {chemin} doit hériter de ModeleSequence")
    parametres = config.get("classe_params", {})
    if not isinstance(parametres, dict):
        raise ValueError(f"sequence.classe_params doit être une table : {parametres!r}")
    try:
        return classe(forme_image, nombre_commandes, config.get("decodeur"),
                      **parametres)
    except TypeError as erreur:
        raise ValueError(f"sequence.classe_params refusés : {erreur}") from erreur
