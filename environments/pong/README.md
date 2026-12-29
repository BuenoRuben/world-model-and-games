# Traverse, environnement `pong`

Le [lanceur](../../scripts/jouer.py) ouvre le jeu avec `uv run python -m scripts.jouer` depuis la racine, lorsque `experience.jeu` vaut `"pong"`. Les valeurs ci-dessous correspondent aux réglages de référence de [pipeline.toml](../../pipeline.toml).

## Du clavier à l'image

[jouer.py](jouer.py) mémorise les touches maintenues et les pressions brèves entre deux images. À 10 FPS, un pas dure environ 100 ms à l'écran. Hors écran, le moteur avance uniquement quand on appelle `avancer`.

[commandes.py](commandes.py) encode Z, S, haut, bas dans cet ordre. Z et S ensemble donnent `[1, 1, 0, 0]` et immobilisent la raquette gauche. On conserve ainsi l'information sur les touches pressées même lorsque leurs effets s'annulent.

[jeu.py](jeu.py) déplace les raquettes, fait avancer la balle, met à jour le score puis demande à [rendu.py](rendu.py) de produire une nouvelle image. Le modèle reçoit le score à travers les pixels uniquement.

## Repères dans l'image

Les coordonnées commencent à zéro. Le coin supérieur gauche d'un objet définit sa position. La colonne x augmente vers la droite et la ligne y vers le bas.

| Zone | Coordonnées de référence |
|---|---|
| Image de 64 × 48 | Colonnes 0 à 63, lignes 0 à 47 |
| Score | Lignes 0 à 5. Chaque barre blanche occupe les lignes 1 à 4. |
| Terrain | Lignes 6 à 47 |
| Raquettes au départ | Lignes 22 à 31, colonnes 2 et 3 à gauche, 60 et 61 à droite |
| Balle au service | Colonnes 31 et 32, lignes 26 et 27 |

## Pourquoi la zone de contact compte

[physique.py](physique.py) calcule d'abord le déplacement vertical. Au contact, la direction horizontale s'inverse. Si le centre de la balle tombe dans le tiers central de la raquette, elle conserve sa direction verticale. Le tiers supérieur oriente le retour vers le haut et le tiers inférieur vers le bas.

Dans le [test du contact central](../../tests/environments/pong/test_physique.py), la balle descend de la ligne 25 à la ligne 26. Elle couvre alors les lignes 26 et 27, les deux lignes centrales d'une raquette qui va de 22 à 31. Une balle arrivant vers le bas et la gauche repart vers le bas et la droite.

Une seule ligne de recouvrement suffit. Une balle occupant les lignes 21 et 22 touche le haut de cette raquette. Sur les lignes 20 et 21, elle la manque.

## Point et fin de match

Le premier service part toujours vers la gauche, quelle que soit la graine. L'image initiale ne montre pas la direction de la balle : avec un côté tiré au hasard, un modèle qui démarre sur cette seule image ne pouvait pas la deviner. Les collectes antérieures à ce choix contiennent des services des deux côtés. Leurs images archivées restent lisibles, mais un ancien match enregistré sans images et servi à droite ne peut plus être rejoué. Après un point, le score apparaît sur l'image renvoyée par ce même pas et la balle repart du centre vers le joueur qui vient de marquer. Au dernier point, elle reste à sa position finale. La limite `jeux.pong.max_pas_episode` termine aussi le match, même à égalité. Les 3 000 pas par défaut correspondent à cinq minutes à 10 FPS. Seuls les appels à `avancer` comptent. Un point marqué au dernier pas est compté sans nouveau service. Appeler `reinitialiser()` pour démarrer un nouveau match.

## Commandes automatiques

Un [contrôleur](controleur.py) pilote les deux raquettes. Il compare le centre de la balle à celui de chaque raquette au moment du tirage. Si les centres sont alignés, il choisit la direction de référence à chances égales. Il tire les deux côtés indépendamment et garde toute la commande pendant 2 à 10 pas inclus, sauf si l’épisode se termine avant.

| Réglage dans `Parametres` | Valeur | Effet au tirage |
|---|---|---|
| `fraction_parties_parfaites` | 0 | Part des parties où les deux joueurs ne manquent jamais la balle, tirée à chaque épisode |
| `probabilite_vers_balle` | 0,5 | 50 % vers la balle |
| `oppose_si_pas_vers_balle` | 0,5 | 50 % des 50 % restants, soit 25 % à l’opposé |
| `deux_si_immobile` | 0,5 | Sur les 25 % immobiles, 12,5 points pour les deux touches et 12,5 pour aucune |
| `probabilite_touche_supplementaire` | 0,005 | 0,5 % par autre touche nommée par Pygame, indépendamment |
| `min_pas_maintien`, `max_pas_maintien` | 2, 10 | Durée uniforme en pas par commande |

La section `[collecte.pong]` de [pipeline.toml](../../pipeline.toml) remplace ces valeurs par défaut. Elle fixe 5 % de parties parfaites et 75 % de commandes vers la balle.

Dans une partie parfaite, la raquette qui reçoit calcule la hauteur d'arrivée de la balle et vise un point d'impact tiré au hasard à chaque frappe. L'autre raquette attend. Personne ne marque : la partie dure toujours `max_pas_episode` pas. 5 % des parties peuvent donc représenter une part bien plus grande des transitions.

Dans les autres parties, ces probabilités concernent la décision initiale. La balle peut ensuite passer de l’autre côté du centre et une raquette peut rester bloquée au bord. Deux tirages consécutifs identiques peuvent donner plus de dix pas de mouvement continu. Les touches supplémentaires restent visibles dans les enregistrements.

## Première collecte

Un lancement local de `uv run python -m scripts.collecter` avec la graine 42, les réglages ci-dessus, 1 000 épisodes et `sauvegarder_images = true` a produit 285 342 transitions. La simulation et l’écriture des NPZ ont pris 26,04 s pour 8,30 Mo de fichiers compressés. Ces mesures décrivent un seul lancement sous Windows, sans entraînement ni partition.

- Les épisodes durent de 140 à 680 pas, avec une moyenne de 285,34. Aucun n’atteint la limite de 3 000 pas.
- On compte 2 999 contacts balle-raquette. 27 épisodes se terminent sans contact.
- Les 16 combinaisons des quatre touches de jeu apparaissent. La moins fréquente, aucune touche de jeu, représente 4 265 pas.
- 135 360 pas (47,44 %) contiennent au moins une touche supplémentaire. Avec 129 touches possibles et 0,5 % par touche, la probabilité par tirage est de `1 − 0,995¹²⁹`, soit environ 47,62 %. Les durées de maintien pondèrent la fréquence observée par pas.

Une nouvelle collecte des trois premiers épisodes avec la même graine et `sauvegarder_images = false` a donné les mêmes commandes et les mêmes pixels après relecture. La présence de toutes les commandes ne garantit pas la diversité des trajectoires ni la qualité du futur modèle.

## Modèle testé

[pipeline.toml](pipeline.toml) utilise 10 latents, 3 images d'historique et un AE appris avec la dynamique. Le dataset se prépare avec `--nom echanges-h3`. Mesures sur 200 pas, partition de test, moyenne des graines 42, 1 et 2 :

| Losses | Images exactes | Balle à 2 pixels au plus | Score juste |
|---|---:|---:|---:|
| Prédiction et cohérence à 0,01 (choisi) | 73,3 % | 78,4 % | 83,3 % |
| Prédiction seule | 66,7 % | 78,1 % | 85,0 % |
| Prédiction et reconstruction | 59,4 % | 73,3 % | 79,8 % |

L'ancien modèle à 256 latents et 4 images d'historique atteignait 42,4 % d'images exactes. Les résultats varient beaucoup d'une graine à l'autre : de 50,4 à 90,6 % pour la prédiction seule.
