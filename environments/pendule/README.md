# Pendule simple

Le pendule part à 45° à gauche et bascule sans fin. Espace le ramène au départ. Tant qu'elle est pressée, il y reste. Les autres touches n'ont aucun effet.

Son angle suit un cosinus, l'approximation habituelle d'un pendule aux petites oscillations. L'amplitude reste donc exactement constante.

## Pourquoi un aller-retour en 40 images ?

L'image est en noir et blanc. Près des extrémités, un pendule trop lent donnerait deux images identiques et le modèle ne saurait plus dans quel sens il repart. Avec les réglages de référence, au moins 25 pixels changent entre deux images. Les 40 paires d'images successives sont toutes différentes. Vérifier ce point en changeant `periode`, `longueur_tige` ou `amplitude_degres`.

## Collecte

Le [contrôleur](controleur.py) presse espace avec une probabilité de 2 % par pas, pendant 1 à 3 pas. Chaque autre touche a 0,2 % de chance par pas, pour que le modèle apprenne à les ignorer. Une partie dure `max_pas_episode` pas.

Tous les départs sont identiques et la graine ne change que les touches. La validation contient donc les mêmes images que l'entraînement : elle vérifie que le mouvement est appris, pas que le modèle généralise.

## Modèle testé

Avec les réglages de [pipeline.toml](pipeline.toml), 2 latents suffisent. L'AE et la dynamique apprennent ensemble, avec un bruit de 0,02. Images exactes sur 200 pas, partition de test, graines 42, 1 et 2 :

| Losses | Images exactes |
|---|---:|
| Prédiction et reconstruction (choisi) | 100 / 99,9 / 100 % |
| Prédiction seule | 100 / 100 / 100 % |
| Prédiction et cohérence à 0,01 | 99,6 / 100 / 100 % |

Le premier choix garde un AE qui reconstruit la dernière image dans 94 à 100 % des cas. Ces modèles repassent par une image à chaque pas. Entraînés sur un seul pas, ils ne savent pas rester dans le latent (`simulation.pas_latents` différent de 0).

## Modèle à mémoire

[pipeline_rnn.toml](pipeline_rnn.toml) entraîne un [modèle qui ne voit jamais d'image](../../README.md#entraîner-un-modèle-à-mémoire). **Ces réglages ne sont qu'un point de départ.** Partition de test, graine 42, mémoire de 2, 60 époques :

| Classe | BCE | Images exactes |
|---|---:|---:|
| `GRU` | 0,078 | 18,5 % |
| `RNN` | 0,060 | 25,8 % |

Le score montait encore à la dernière époque. Une seule graine ne permet pas de dire laquelle est la meilleure.
