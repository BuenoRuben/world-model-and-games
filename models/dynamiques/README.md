# Dynamiques

Une dynamique prédit le prochain latent à partir des latents de l'historique et de la touche. `dynamique.architecture` la choisit dans le TOML.

| Architecture | Comment elle lit l'historique |
|---|---|
| `"mlp"` | Tous les latents et la touche d'un coup, collés bout à bout |
| `"utils.custom.rnn.RNN"` ou `"utils.custom.rnn.GRU"` | Les latents un par un, du plus ancien au plus récent, la touche collée au dernier |
| `"utils.custom.gatel0rd.GateL0RD"` | Comme un RNN, mais chaque valeur de la mémoire ne change que si sa porte s'ouvre |
| `"utils.custom.transformer.Transformer"` | Tous les latents, la touche collée au dernier, en choisissant par attention lesquels regarder |

```toml
[autoencodeur]
encodage = "separe"  # un latent par image, ou "conjoint" pour un latent par fenêtre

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

Avec `encodage = "conjoint"`, chaque architecture reçoit un latent pour les H images de la fenêtre. Pour H = 3, la commande associée à [0, 1, 2] sert à prédire le latent de [1, 2, 3]. Le delta se rapporte à la fenêtre courante et la cohérence à la fenêtre suivante. Le décodeur restitue les trois images, dont la dernière est la nouvelle observation. La durée d’apprentissage et la fréquence de réencodage restent indépendantes de H.

**La mémoire `h` est gardée du début à la fin de la partie.** Au départ, le modèle lit tout l'historique. Ensuite, chaque pas lit seulement le dernier latent, la touche et `h`. L dit seulement d'où vient ce latent : de l'encodeur, ou de la prédiction précédente. Le modèle peut donc retenir plus que les `dataset.longueur_historique` dernières images. Le Transformer relit son contexte de latents à chaque pas.

### Choisir les entrées de la prédiction

Pour RNN et GRU, `entree_sortie = "latent_action_memoire"` dans `[dynamique.architecture_params]` donne au MLP de sortie le latent courant, la commande et la dernière couche de mémoire mise à jour. Avec un latent de 32, deux commandes et `memoire = 8`, il reçoit 42 valeurs. Sa largeur cachée reste `dimension`. Le défaut `"memoire"` conserve le réseau d’origine. Les deux variantes appliquent `activation_sortie` avant l’addition éventuelle du delta.

### Initialiser la mémoire

Pour RNN, GRU et GateL0RD, `initialisation_memoire = "mlp"` dans `[dynamique.architecture_params]` remplace le défaut `"zero"`. Un MLP à une couche cachée ReLU de largeur `dimension` lit le dernier latent disponible avant la première commande. Il produit une mémoire par couche. En séparé, la lecture de l’historique suit cette initialisation. Le MLP intervient une fois par séquence d’apprentissage ou épisode, même si les images sont réencodées entre deux prédictions.

### Normaliser les latents

Dans `[dynamique]`, `normalisation_latents = "standard"` standardise chaque coordonnée avant la dynamique. Le défaut `"none"` garde les valeurs originales. Chaque départ du train compte une fois (image courante en séparé, fenêtre en conjoint). L’écart-type de population est borné en dessous par 0,000001. Le modèle enregistre ces statistiques dans ses poids. Une reprise retrouve celles du modèle chargé. Si l’encodeur apprend, une passe supplémentaire les actualise après chaque époque avant la validation. Le décodeur et la cohérence restent dans l’espace original. Pour un delta, seule l’échelle est rétablie avant addition au latent courant.

### Apprendre à garder sa mémoire

```toml
[entrainement]
pas_latents = 0        # repartir d'une vraie image à chaque pas
longueur_sequence = 6  # 6 prédictions à la suite, avec la même mémoire
```

Sans `longueur_sequence`, L = 0 donne une seule prédiction par exemple : le modèle n'apprend pas à réutiliser `h`, et un avertissement le signale. Voir [Apprendre à enchaîner des pas](../../README.md#apprendre-à-enchaîner-des-pas-dans-le-latent).

Le schéma montre la simulation, qui réencode les images prédites. À l'entraînement, ce sont les vraies images qui sont réencodées.

## GateL0RD

```toml
[dynamique]
architecture = "utils.custom.gatel0rd.GateL0RD"
architecture_params = { dimension = 32, bruit_portes = 0.1 }

[losses.portes]
lambda = 0.001
```

Un RNN ou un GRU recalcule un peu toute sa mémoire à chaque pas. Dans GateL0RD ([Gumbsch, Butz et Martius, 2021](https://arxiv.org/abs/2110.15949)), chaque valeur de `h` a une porte :

```text
 z + touche ──┬───────────────────────────┐
              ▼                           ▼
 h avant ─► [porte] ──► h après ───► [ sortie ] ──► prochain z
            fermée : h est recopiée exactement
            ouverte : h va vers une nouvelle valeur
```

- **Sortie.** Elle lit aussi le latent et la touche, car une porte fermée les empêche d'entrer dans `h`. Dans RNN et GRU, elle lit seulement `h`.
- **Pénalité.** `losses.portes` ajoute `lambda` fois la part de portes ouvertes, entre 0 et 1. Trop grand, `lambda` ferme toutes les portes et le modèle ne retient plus rien. Suivre `train_portes` dans `metriques.csv`. Un `lambda` non nul est refusé avec une dynamique sans portes.
- **`bruit_portes`** est l'écart-type du bruit ajouté avant l'ouverture, à l'entraînement seulement. Il aide une porte presque fermée à se rouvrir.
- **Taille.** `dimension = 32` donne 12 738 paramètres sur le pendule, contre 12 962 pour le GRU avec 36.

La cellule suit le [code des auteurs](https://github.com/martius-lab/GateL0RD), avec une couche par réseau. Ici, le latent et la touche passent d'abord par une projection, et une dernière couche donne le prochain latent.

## Transformer

```toml
[dynamique]
architecture = "utils.custom.transformer.Transformer"
architecture_params = { dimension = 32, couches = 1, tetes = 4, cachees = 64 }
```

Dans `[dynamique.architecture_params]`, `longueur_contexte = 8` garde les huit derniers couples latent-commande, y compris le courant. Chaque prédiction relit ce contexte causal. Au démarrage, les commandes antérieures indisponibles en séparé valent zéro. Un réencodage ne vide pas le contexte. Sans réglage, le mode séparé relit comme avant les H images avec la seule commande courante. Le mode conjoint démarre avec une fenêtre et utilise par défaut un contexte de taille 1. Le Transformer ne possède pas de mémoire récurrente. `latent_2d` montre donc ses latents, mais refuse `--memoire`.

- `dimension` est la largeur interne, à ne pas confondre avec `dimension_latente`. Elle doit être divisible par `tetes`, le nombre de lectures faites en parallèle.
- `cachees` est la taille de la couche cachée qui suit chaque attention.
- **Positions.** L'attention seule ignore l'ordre. Un vecteur appris par place indique quelle image est la plus récente.
- **Masque causal.** Chaque élément ne regarde que lui-même et ceux d'avant. L'image à prédire n'est jamais dans les entrées, avec ou sans masque.

Pour les autres réglages, L fonctionne comme dans le schéma ci-dessus : seuls les latents de l'historique passent d'un pas au suivant.

## Ajouter une architecture

[DynamiqueSequentielle](sequentielle.py) prépare la séquence, une classe code seulement comment la lire. La méthode `latents_visibles`, commune à toutes les dynamiques, donne les points que dessine `utils.latent_2d`. Voir [Écrire sa dynamique](../../utils/custom/README.md#écrire-sa-dynamique).
