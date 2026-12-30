# Fonctions et modèles personnalisés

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

## Écrire son modèle à mémoire

`sequence.classe` désigne une classe qui hérite de [ModeleSequence](../sequence.py). La base fournit l'état de départ appris, le décodeur, l'entraînement et la sauvegarde. La classe décrit seulement comment la mémoire avance, comme dans [rnn.py](rnn.py) :

```python
class Cumul(ModeleSequence):
    """Ajouter à la mémoire un vecteur appris par touche."""

    def __init__(self, *arguments, **parametres):
        super().__init__(*arguments, **parametres)
        self.touches = nn.Linear(self.nombre_commandes, self.dimension_memoire)

    def avancer(self, memoire, commandes):
        # (B, D) et (B, T, touches) -> (B, T, D)
        return memoire[:, None] + self.touches(commandes).cumsum(dim=1)
```

`avancer` reçoit toute la suite de touches en une fois. Sur GPU, c'est environ 4 fois plus rapide qu'une boucle Python touche par touche. La donner en plusieurs morceaux doit donner les mêmes mémoires.

Pour choisir l'époque gardée, `sequence.metrique_early_stopping = "utils.custom.metrique_sequence_exacte.sequence_exacte"` compte les images entièrement justes. Le modèle ne reçoit jamais d'image, donc cette part est déjà celle d'une simulation. L'image de départ n'est pas comptée.

## À savoir

Contrairement à une métrique, une classe de modèle reste nécessaire pour recharger ses poids : ne pas la renommer.


La métrique n'entre pas dans les gradients, contrairement aux [losses](../../README.md#équilibrer-les-losses). Une fois l'entraînement terminé, elle ne sert plus : renommer le fichier n'empêche pas de recharger les modèles.
