# Dynamiques

Une dynamique prédit le prochain latent à partir des latents de l'historique et de la touche. `dynamique.architecture` la choisit dans le TOML.

| Architecture | Comment elle lit l'historique |
|---|---|
| `"mlp"` | Tous les latents et la touche d'un coup, collés bout à bout |
| `"utils.custom.rnn.RNN"` ou `"utils.custom.rnn.GRU"` | Les latents un par un, du plus ancien au plus récent, la touche collée au dernier |
| `"utils.custom.transformer.Transformer"` | Tous les latents, la touche collée au dernier, en choisissant par attention lesquels regarder |

```toml
[autoencodeur]
encodage = "separe"  # un latent par image, exigé par RNN, GRU et Transformer

[dynamique]
architecture = "utils.custom.rnn.GRU"
architecture_params = { dimension = 64, couches = 1 }
```

`dimension` est la taille de la mémoire et `couches` le nombre de couches empilées. Pour une petite mémoire, ajouter `memoire = 2` : `dimension` règle alors les couches cachées placées avant et après elle. Pour garder les 13 000 paramètres du MLP du pendule, prendre `dimension = 88` avec `GRU` et `90` avec `RNN`. `[dynamique.mlp]` ne sert alors plus. La touche entre dans la mémoire en même temps que l'image : elle peut ainsi tout effacer, comme espace qui remet le pendule au départ.

## Prédire un changement et ignorer les plus petits

```toml
[dynamique]
architecture = "utils.custom.rnn.GRU"
predict_delta = true
architecture_params = { dimension = 36, activation_sortie = "softshrink:0.1" }
```

`activation_sortie` marche comme dans `[dynamique.mlp]`, avec les mêmes noms, et vaut `"identity"` par défaut. Elle s'applique à la sortie du réseau, avant l'addition au latent de la dernière image. Ici, un changement entre −0,1 et 0,1 devient 0 et le latent ne bouge pas. Voir [Prédire le changement du latent](../README.md#prédire-le-changement-du-latent).

## Ce que lit un RNN avec L = 5 et L = -1

L est `pas_latents` : le nombre de pas enchaînés dans le latent avant de repasser par une image.

![Avec L = 5, le pas 1 part des images de départ, les pas 2 à 6 lisent des latents prédits, puis l'image 6 est arrondie et réencodée pour le pas 7, tandis que la mémoire continue. Avec L = -1, seule l'image de départ est encodée et le RNN ne lit plus que ses prédictions dès le pas 2.](../../Schemas/dynamique_rnn.svg)

| | L = 5 | L = -1 |
|---|---|---|
| Image réencodée | La dernière, tous les 6 pas | Aucune après le départ |
| Erreurs du latent | L'arrondi peut les effacer au pas 7, puis 13, etc. | Elles s'accumulent jusqu'à la fin |

**La mémoire `h` est gardée du début à la fin de la partie.** Au départ, le modèle lit tout l'historique. Ensuite, chaque pas lit seulement le dernier latent, la touche et `h`. L dit seulement d'où vient ce latent : de l'encodeur, ou de la prédiction précédente. Le modèle peut donc retenir plus que les `dataset.longueur_historique` dernières images. `Transformer` n'a pas de `h` et relit l'historique à chaque pas.

### Apprendre à garder sa mémoire

```toml
[entrainement]
pas_latents = 0        # repartir d'une vraie image à chaque pas
longueur_sequence = 6  # 6 prédictions à la suite, avec la même mémoire
```

Sans `longueur_sequence`, L = 0 donne une seule prédiction par exemple : le modèle n'apprend pas à réutiliser `h`, et un avertissement le signale. Voir [Apprendre à enchaîner des pas](../../README.md#apprendre-à-enchaîner-des-pas-dans-le-latent).

Le schéma montre la simulation, qui réencode les images prédites. À l'entraînement, ce sont les vraies images qui sont réencodées.

## Transformer

```toml
[dynamique]
architecture = "utils.custom.transformer.Transformer"
architecture_params = { dimension = 32, couches = 1, tetes = 4, cachees = 64 }
```

Un RNN met à jour une mémoire à chaque image, puis oublie l'image. Un Transformer n'a pas de mémoire : il garde toutes les images de l'historique et les relit à chaque prédiction. `latent_2d` montre donc ses latents, mais refuse `--memoire`.

- `dimension` est la largeur interne, à ne pas confondre avec `dimension_latente`. Elle doit être divisible par `tetes`, le nombre de lectures faites en parallèle.
- `cachees` est la taille de la couche cachée qui suit chaque attention.
- **Positions.** L'attention seule ignore l'ordre. Un vecteur appris par place indique quelle image est la plus récente.
- **Masque causal.** Chaque élément ne regarde que lui-même et ceux d'avant. L'image à prédire n'est jamais dans les entrées, avec ou sans masque.

Pour les autres réglages, L fonctionne comme dans le schéma ci-dessus : seuls les latents de l'historique passent d'un pas au suivant.

## Ajouter une architecture

[DynamiqueSequentielle](sequentielle.py) prépare la séquence, une classe code seulement comment la lire. La méthode `latents_visibles`, commune à toutes les dynamiques, donne les points que dessine `utils.latent_2d`. Voir [Écrire sa dynamique](../../utils/custom/README.md#écrire-sa-dynamique).
