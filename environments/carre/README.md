# Carré à déplacer

Un carré se déplace dans une image de 20 × 20 avec les quatre flèches. `jeux.carre.cote` fixe son côté en pixels, 1 par défaut dans [pipeline.toml](../../pipeline.toml). Un carré aussi grand ou plus grand que l'image est refusé, car il ne pourrait pas bouger. Il avance d'un pixel par pas et par axe, y compris en diagonale. Deux flèches opposées s'annulent et les bords l'arrêtent. Il part du centre, un demi-pixel plus haut et plus à gauche si la place restante est impaire.

## Pourquoi une seule image d'historique ?

Le carré n'a pas d'élan. Sa colonne et sa ligne, visibles sur une seule image, décrivent tout son état. Un carré de 1 pixel a 20 × 20 = 400 positions. Deux latents peuvent donc suffire, un par axe.

## Collecte

Le [contrôleur](controleur.py) choisit une direction ou aucune sur chaque axe et la garde 1 à 10 pas. Les flèches opposées sont pressées ensemble avec une probabilité de 5 % par axe à chaque tirage. Chaque touche sans effet a 0,2 % de chance par pas. Le carré part toujours du centre et la graine ne change que les touches. La validation contient donc les mêmes positions que l'entraînement.
