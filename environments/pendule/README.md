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

## Avec une dynamique RNN, GRU ou Transformer

[pipeline_gru.toml](pipeline_gru.toml) remplace le MLP par une [dynamique séquentielle](../../models/dynamiques/README.md), avec un latent de 2 valeurs par image. Images exactes sur 200 pas, partition de test, 10 époques pour tous et presque le même nombre de paramètres :

| Dynamique | Encodage | Paramètres | Graine | Image à chaque pas (`pas_latents = 0`) | Rester dans le latent (`-1`) |
|---|---|---:|---:|---:|---:|
| `GRU`, dimension 36 | séparé | 12 998 | 42 / 1 / 2 | 100 / 100 / 100 % | 28,6 / 13,1 / 9,0 % |
| `RNN`, dimension 53 | séparé | 13 093 | 42 | 100 % | 9,0 % |
| MLP | conjoint | 12 994 | 42 | 98,5 % | 0,5 % |
| `Transformer`, réglages par défaut | séparé | 13 090 | 42 | 36,5 % | 11,8 % |
| MLP | séparé | 13 122 | 42 | 23,7 % | 2,6 % |

Dans cet essai, `RNN` et `GRU` apprennent donc plus vite que le MLP à taille égale. Le MLP n'a qu'une graine ici et rejoint 99,9 à 100 % avec ses 40 époques habituelles.

Le `Transformer` apprend bien plus lentement ici, avec une seule graine et sans recherche de réglages. Deux images d'historique laissent peu de choix à son attention.

Le score varie beaucoup d'une époque à l'autre, par exemple de 100 à 30 % puis 100 % pour un GRU. Garder `metrique_early_stopping` sur la simulation, qui retient la bonne époque. Entraînés sur un seul pas, ces modèles ne savent pas non plus rester dans le latent.
