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

## Avec une dynamique RNN ou GRU

[pipeline_gru.toml](pipeline_gru.toml) remplace le MLP par une [dynamique séquentielle](../../models/dynamiques/README.md), avec un latent de 2 valeurs par image. Images exactes sur 200 pas, partition de test, 10 époques :

| Dynamique | Graine | Paramètres | Image à chaque pas (`pas_latents = 0`) | Rester dans le latent (`-1`) |
|---|---:|---:|---:|---:|
| `GRU` | 42 | 33 858 | 100 % | 15,8 % |
| `GRU` | 1 | 33 858 | 100 % | 21,2 % |
| `GRU` | 2 | 33 858 | 100 % | 19,4 % |
| `RNN` | 42 | 17 218 | 100 % | 28,4 % |

Entraînés sur un seul pas, ces modèles ne savent pas non plus rester dans le latent. Sur ce jeu, deux images suffisent pour connaître la position et le sens : une dynamique séquentielle fonctionne, mais n'apporte pas d'avantage sur le MLP.
