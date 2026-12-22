# Ajouter un environnement visuel

Le moteur produit une image à chaque pas. La fenêtre affiche cette image agrandie. Cette séparation permet d'utiliser le même moteur au clavier et pendant une collecte sans écran.

## Interface commune

Chaque jeu hérite de [EnvironnementBase](base.py). Il indique `canaux`, `hauteur`, `largeur`, `pixel_min`, `pixel_max` et `longueur_historique_recommandee`. Le nombre d'images effectivement utilisé vient de `dynamique.longueur_historique` dans [pipeline.toml](../pipeline.toml).

| Méthode | Résultat et convention |
|---|---|
| `reinitialiser(graine=42)` | Démarre un épisode et renvoie un historique de forme `(T, C, H, W)`. |
| `rendre()` | Renvoie l'image courante en `torch.uint8` de forme `(C, H, W)` sans avancer le jeu. |
| `avancer(touches)` | Avance d'un pas et renvoie l'image suivante et un booléen de fin d'épisode. `[]` signifie qu'aucune touche n'est pressée. |
| `encoder_entrees(touches)` | Traduit les touches en tenseur selon les conventions du jeu. |

`_historique_initial()` répète l'image initiale. Ces copies ne représentent aucune commande réelle. Deux images de départ identiques ne permettent donc pas de déduire une vitesse. Chaque observation doit rester intacte après l'appel suivant pour que l'on puisse conserver les images d'une partie.

## Brancher un nouveau jeu

1. Créer un sous-dossier directement sous `environnements/` avec un nom de module Python. Les noms commençant par un point ou un tiret bas sont ignorés.
2. Implémenter l'interface et, pour le jeu manuel, fournir `jouer(config)` dans `jouer.py`. Pour prendre en charge `--enregistrer`, accepter aussi le paramètre nommé `enregistrer=False` et construire un [Enregistrement](../utils/enregistrement.py) à la fin du match. Pour la relecture sans images, fournir `creer_jeu(reglages, graine)` dans `jeu.py`. Cette fonction renvoie le jeu initialisé avec les réglages et la graine du match. Le [lanceur](../scripts/jouer.py) sélectionne ce module selon `experience.jeu`. Un jeu qui n'a besoin d'aucun paramètre spécifique peut se passer de section TOML.
3. Créer la fabrique de référence décrite dans le [guide des tests](../tests/README.md). Vérifier que les deux tests communs passent et couvrir les règles propres au jeu.

Le [premier environnement](pong/README.md) illustre la séparation entre les touches enregistrées, leurs effets et les pixels observés.

## Collecter sans écran

La [boucle commune](../utils/collecte.py) utilise `creer_jeu(reglages, graine)` puis construit un seul `Controleur(graine, parametres)` du module `controleur.py` de l’environnement. Sa méthode `choisir_commande(jeu)` lit l’objet du jeu et renvoie toutes les touches du pas. Elle ne modifie pas le jeu. Seul `avancer` fait avancer la simulation et décide de sa fin.

Définir les réglages du contrôleur dans une classe de données `Parametres` sans argument obligatoire, sérialisable en JSON. Le lanceur sauvegarde ces valeurs dans `collecte.json`.

Pour ajouter des compteurs propres au jeu, fournir `Diagnostics(jeu)` dans `diagnostics.py`. La boucle appelle `observer(jeu)` après chaque pas et additionne les valeurs numériques de `resultat(jeu)` sur les épisodes.

La graine de collecte permet de tirer sans remise une paire de graines par épisode. L’une initialise le jeu et figure dans le NPZ. L’autre pilote les choix du contrôleur. Son tirage reste indépendant de la durée des épisodes précédents. Un nouveau contrôleur est créé à chaque épisode.
