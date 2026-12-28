# Pendule simple

Le pendule part à 45° à gauche et bascule sans fin. Espace le ramène au départ. Tant qu'elle est pressée, il y reste. Les autres touches n'ont aucun effet.

Son angle suit un cosinus, l'approximation habituelle d'un pendule aux petites oscillations. L'amplitude reste donc exactement constante.

## Pourquoi un aller-retour en 40 images ?

L'image est en noir et blanc. Près des extrémités, un pendule trop lent donnerait deux images identiques et le modèle ne saurait plus dans quel sens il repart. Avec les réglages de référence, au moins 25 pixels changent entre deux images. Les 40 paires d'images successives sont toutes différentes. Vérifier ce point en changeant `periode`, `longueur_tige` ou `amplitude_degres`.

## Collecte

Le [contrôleur](controleur.py) presse espace avec une probabilité de 2 % par pas, pendant 1 à 3 pas. Chaque autre touche a 0,2 % de chance par pas, pour que le modèle apprenne à les ignorer. Une partie dure `max_pas_episode` pas.

Tous les départs sont identiques et la graine ne change que les touches. La validation contient donc les mêmes images que l'entraînement : elle vérifie que le mouvement est appris, pas que le modèle généralise.

## Modèle testé

Avec les réglages de [pipeline.toml](pipeline.toml), 2 latents suffisent. L'AE et la dynamique apprennent ensemble (`gel_autoencodeur = 0`). Sur 1 000 pas sans touche, le modèle `pendule-2d-ensemble-42` donne exactement les images du vrai pendule. Espace redonne l'image de départ depuis les 40 positions. Un appui d'un seul pas aux positions 2 ou 38 laisse une image de retard.

Ce modèle a été entraîné par un script d'essai, avant l'ajout du gel au lanceur.
