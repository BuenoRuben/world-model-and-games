# Fonctions et architectures personnalisées

Ajouter ici ses propres fonctions ou architectures, puis donner leur chemin dans le TOML. Aucun autre fichier n'est à modifier.

## Choisir quand s'arrêter et quelle époque garder

```toml
[dynamique]
metrique_early_stopping = "utils.custom.metrique_simulation_exacte.simulation_exacte"

[simulation]
pas_latents = 0
pas_simulation = 200
```

`simulation_exacte` rejoue les parties de validation avec leurs touches et compte les images entièrement justes. Avec la valeur par défaut, `"loss"`, l'entraînement est jugé sur une seule image prédite. Un modèle peut avoir une meilleure loss et moins bien tenir une longue simulation.

Exiger une image parfaite convient aux petits jeux. Pour Pong, le score peut rester proche de 0 : garder `"loss"` ou écrire une métrique plus souple.

## Écrire sa métrique

Créer par exemple `utils/custom/metrique_pixels.py` :

```python
def pixels_justes(modele, dataset, reglages) -> float:
    """Plus le score est grand, meilleur est le modèle."""
    mesures = modele.evaluer(dataset, reglages["batch_size"])
    return 1 - mesures["modele"]["mae"]
```

Puis choisir `metrique_early_stopping = "utils.custom.metrique_pixels.pixels_justes"`.

- `modele` est le world model, déjà en mode évaluation et sans gradient. Il n'y a donc ni bruit ni dropout.
- `dataset` est la partition de validation.
- `reglages` réunit les sections `[dynamique]` et `[simulation]` du TOML. On peut y ajouter ses propres réglages.
- Le score doit être un nombre fini. À score égal, l'époque avec la plus petite loss de validation est gardée.

## Peser les pas d'une séquence

`entrainement.poids_pas = "utils.custom.poids_pas.croissant"` donne plus d'importance aux derniers pas. Une fonction reçoit le nombre de pas et renvoie un poids par pas, positif ou nul :

```python
def deux_derniers(nombre):
    """Ne noter que les deux derniers pas."""
    return [0] * (nombre - 2) + [1, 1]
```

## Écrire sa dynamique

`dynamique.architecture` désigne une classe, comme celles de [rnn.py](rnn.py). Pour lire les latents dans l'ordre, hériter de [DynamiqueSequentielle](../../models/dynamiques/sequentielle.py) et coder `_lire` :

```python
class Cumul(DynamiqueSequentielle):
    """Additionner tout ce qui a été lu depuis le début de la partie."""

    def _lire(self, sequence, memoire=None):
        # sequence : (parties, éléments, dimension), un état après chaque élément
        etats = sequence.tanh().cumsum(dim=1)
        if memoire is not None:
            etats = etats + memoire
        # À garder pour le pas suivant : (parties, couches, dimension), ici une couche
        return etats, etats[:, -1:]
```

Si l'architecture n'a pas de mémoire, comme `Transformer`, écrire `a_une_memoire = False` dans la classe et renvoyer `None` à la place de la mémoire.

`architecture_params` est transmis à la classe. `dimension` et `activation_sortie` sont communs à toutes, `couches` est propre à `RNN` et `GRU`. Sans lecture dans l'ordre, hériter directement de [Dynamique](../../models/dynamiques/base.py), et coder `_calculer` et `latents_visibles`, les points que montre `latent_2d`.

Contrairement à une métrique, la classe reste nécessaire pour recharger le modèle : ne pas la renommer.

## À savoir

La métrique n'entre pas dans les gradients, contrairement aux [losses](../../README.md#équilibrer-les-losses). Une fois l'entraînement terminé, elle ne sert plus : renommer le fichier n'empêche pas de recharger les modèles.
