"""Comportements communs aux modèles du projet."""

from torch import nn


class Modele(nn.Module):
    """Permettre de figer les paramètres et le mode de fonctionnement."""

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
