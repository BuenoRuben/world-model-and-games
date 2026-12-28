# Carré à déplacer

Un carré de 4 pixels de côté se déplace dans une image de 20 × 20 avec les quatre flèches. Il avance d'un pixel par pas et par axe, y compris en diagonale. Deux flèches opposées s'annulent et les bords l'arrêtent. Il part du centre.

## Pourquoi une seule image d'historique ?

Le carré n'a pas d'élan. Sa colonne et sa ligne, visibles sur une seule image, décrivent tout son état. Il y a 17 × 17 = 289 positions. Deux latents peuvent donc suffire, un par axe.

## Collecte

Le [contrôleur](controleur.py) choisit une direction ou aucune sur chaque axe et la garde 1 à 10 pas. Les flèches opposées sont pressées ensemble avec une probabilité de 5 % par axe à chaque tirage. Chaque touche sans effet a 0,2 % de chance par pas. Le carré part toujours du centre et la graine ne change que les touches. La validation contient donc les mêmes positions que l'entraînement.
