# Carré à déplacer

Un carré se déplace dans une petite image avec les quatre flèches. `jeux.carre.cote` fixe son côté en pixels, 1 par défaut dans [pipeline.toml](../../pipeline.toml). Un carré aussi grand ou plus grand que l'image est refusé, car il ne pourrait pas bouger. Il avance d'un pixel par pas et par axe, y compris en diagonale. Deux flèches opposées s'annulent et les bords l'arrêtent. Il part du centre, un demi-pixel plus haut et plus à gauche si la place restante est impaire.

## Pourquoi une seule image d'historique ?

Le carré n'a pas d'élan. Sa colonne et sa ligne, visibles sur une seule image, décrivent tout son état. En 5 × 5, un carré de 1 pixel a 25 positions. Deux latents peuvent donc suffire, un par axe.

## Changer la taille de l'image

`largeur` et `hauteur` se règlent dans `[jeux.carre]`. Une nouvelle taille demande une nouvelle collecte et un nouveau dataset. Trois configurations complètes sont fournies :

| Image | Positions | Configuration |
|---|---:|---|
| 5 × 5, la plus avancée | 25 | [pipeline.toml](pipeline.toml) |
| 10 × 10 | 100 | [pipeline-10x10.toml](pipeline-10x10.toml) |
| 20 × 20 | 400 | [pipeline-20x20.toml](pipeline-20x20.toml) |

### En 10 × 10

Avec 125 parties, 60 époques d'un entraînement sur un seul pas prennent environ 3 minutes sur une RTX 5050 pour ordinateur portable. L'époque gardée est choisie en [rejouant les parties de validation](../../utils/custom/README.md).

| Losses, trois graines chacune | Images exactes, 1 000 promenades de 200 pas | Positions reconstruites par l'AE |
|---|---:|---:|
| Prédiction et cohérence à 0,01 (choisi) | 99,8 à 100 % | 96 à 100 sur 100 |
| Prédiction seule | 100 % | 1 à 5 sur 100 |
| Prédiction et reconstruction | 64,9 à 100 % | 100 sur 100 |

Ces trois lignes concernent des modèles entraînés sur un seul pas, qui repassent par une image à chaque pas. La configuration enchaîne maintenant 6 prédictions (`entrainement.pas_latents = 5`) : sur trois graines, 100 % d'images exactes en repassant par l'image, et 92,8 à 96,2 % sans jamais y repasser. Sans aucune touche pressée, le latent dérive encore : 14 % après 200 pas.

La prédiction pousse le modèle à ranger côte à côte les positions voisines, alors que la reconstruction demande seulement de les distinguer. La [cohérence](../../README.md#équilibrer-les-losses) permet en plus à l'AE de reconstruire ses images. Ces scores ne se comparent pas à ceux en 20 × 20, plus difficile.

```powershell
Copy-Item environments/carre/pipeline-10x10.toml pipeline.toml
uv run python -m scripts.collecter --nom carre-10x10
uv run python -m scripts.preparer_dataset --collecte carre-10x10 --nom carre-10x10
uv run python -m scripts.entrainer
```

L'architecture de l'AE doit suivre. Avec deux couches de stride 2, une largeur de 10 devient 5 puis 2, et le décodeur remonte à 8 au lieu de 10. Le modèle est alors refusé. En 10 × 10, la seconde couche garde donc un stride de 1. Les tailles divisibles par 4, comme 8, 12 ou 16, gardent l'architecture de 20 × 20.

## Ne plus dériver en 5 × 5

[pipeline.toml](pipeline.toml) contient ces réglages : 25 positions, un réseau de 12 400 poids et une simulation qui ne repasse jamais par une image. Images exactes, moyenne de trois graines, avec des pauses dans la collecte. Sans touche, on part de chacune des 25 positions.

| Dynamique | Époques | Sans touche, 200 pas | Promenades de 200 pas |
|---|---:|---:|---:|
| Latent complet | 60 | 39 % | 96,4 % |
| `predict_delta` | 60 | 39 % | 96,2 % |
| `predict_delta` et `softshrink:0.05` | 60 | 88 % | 97,5 % |
| `predict_delta` et `softshrink:0.15` | 60 | 100 % | 88,2 % (70 à 99 %) |
| **`predict_delta` et `softshrink:0.15` (choisi)** | **120** | **98,7 %** | **97,4 % (94 à 100 %)** |

Sans seuil, un petit changement s'ajoute à chaque pas et le latent glisse vers une case voisine. [Softshrink](../../models/README.md#prédire-le-changement-du-latent) le met à 0. Le seuil ralentit l'apprentissage, d'où les 120 époques, soit environ 3 min 20 sur CPU. Il vaut environ un dixième de l'écart entre deux cases, car le modèle choisit l'échelle de ses latents.

## Collecte

Le [contrôleur](controleur.py) choisit une direction ou aucune sur chaque axe et la garde 1 à `max_pas_maintien` pas, 10 par défaut.

Sans correction, le carré passe la moitié du temps contre un bord, car il y reste tant que sa direction y mène. `attraction_centre` (0,7 dans `[collecte.carre]`) le ramène : à chaque tirage, la probabilité d'aller vers le centre augmente avec la distance, de 0 au milieu à 0,7 contre un bord. Sinon, la direction reste tirée au hasard et les bords restent visités.

`probabilite_pause` ajoute des pauses : à chaque tirage, toutes les flèches peuvent être lâchées pendant 1 à `max_pas_pause` pas. À 0, sa valeur par défaut, il n'y a aucune pause et une même graine redonne les mêmes parties qu'avant ce réglage. Sans pause, moins de 7 % des pas ne demandent aucun déplacement, et le modèle [dérive quand on ne fait rien](https://github.com/BuenoRuben/world-model-and-games/issues/61). En 5 × 5, avec des déplacements de 3 pas au plus, une probabilité de 0,05 et des pauses de 20 pas au plus donnent environ un quart de pas sans flèche. Une probabilité faible suffit, car une pause dure bien plus longtemps qu'un déplacement.

Les flèches opposées sont pressées ensemble avec une probabilité de 5 % par axe à chaque tirage. Chaque touche sans effet a 0,2 % de chance par pas. Le carré part toujours du centre et la graine ne change que les touches. La validation contient donc les mêmes positions que l'entraînement.

## Modèle testé en 20 × 20

[pipeline-20x20.toml](pipeline-20x20.toml) entraîne l'AE et la dynamique ensemble, avec la seule loss de prédiction et un bruit de 0,02. Images exactes sur 1 000 promenades de 200 pas, trois graines chacune :

| Losses | Images exactes | Positions reconstruites par l'AE |
|---|---:|---:|
| Prédiction seule (choisi) | 92,9 à 99,3 % | 1 à 2 sur 400 |
| Prédiction et cohérence à 0,01 | 60,2 à 83,4 % | 378 à 397 sur 400 |
| Prédiction et reconstruction | 30,2 à 53,9 % | 388 à 400 sur 400 |

La simulation réencode chaque image prédite. Un AE qui ne reconstruit pas ses images ne la gêne donc pas.
