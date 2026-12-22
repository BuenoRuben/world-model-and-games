# Ajouter un environnement visuel

Le moteur produit une image à chaque pas. La fenêtre affiche cette image agrandie. Cette séparation permet d'utiliser le même moteur au clavier et pendant une collecte sans écran.

## Interface commune

Chaque jeu hérite de [BaseEnvironment](base.py). Il indique `channels`, `height`, `width`, `pixel_min`, `pixel_max` et `recommended_history_length`. Le nombre d'images effectivement utilisé vient de `dynamics.history_length` dans [pipeline.toml](../pipeline.toml).

| Méthode | Résultat et convention |
|---|---|
| `reset(seed=42)` | Démarre un épisode et renvoie un historique de forme `(T, C, H, W)`. |
| `render()` | Renvoie l'image courante en `torch.uint8` de forme `(C, H, W)` sans avancer le jeu. |
| `step(keys)` | Avance d'un pas et renvoie l'image suivante et un booléen de fin d'épisode. `[]` signifie qu'aucune touche n'est pressée. |
| `encode_inputs(keys)` | Traduit les touches en tenseur selon les conventions du jeu. |

`_initial_history()` répète l'image initiale. Ces copies ne représentent aucune commande réelle. Deux images de départ identiques ne permettent donc pas de déduire une vitesse. Chaque observation doit rester intacte après l'appel suivant pour que l'on puisse conserver les images d'une partie.

## Brancher un nouveau jeu

1. Créer un sous-dossier directement sous `environments/` avec un nom de module Python. Les noms commençant par un point ou un tiret bas sont ignorés.
2. Implémenter l'interface et, pour le jeu manuel, fournir `play(config)` dans `play.py`. Pour prendre en charge `--record`, accepter aussi le paramètre nommé `record=False` et construire un [Recording](../utils/recording.py) à la fin du match. Pour la relecture sans images, fournir `create_game(settings, seed)` dans `game.py`. Cette fonction renvoie le jeu initialisé avec les réglages et la graine du match. Le [lanceur](../scripts/play.py) sélectionne ce module selon `experiment.game`. Un jeu qui n'a besoin d'aucun paramètre spécifique peut se passer de section TOML.
3. Créer la fabrique de référence décrite dans le [guide des tests](../tests/README.md). Vérifier que les deux tests communs passent et couvrir les règles propres au jeu.

Le [premier environnement](pong/README.md) illustre la séparation entre les touches enregistrées, leurs effets et les pixels observés.

## Collecter sans écran

La [boucle commune](../utils/collection.py) utilise `create_game(settings, seed)` puis construit un seul `Controller(seed, parameters)` du module `controller.py` de l’environnement. Sa méthode `choose_action(game)` lit l’objet du jeu et renvoie toutes les touches du pas. Elle ne modifie pas le jeu. Seul `step` fait avancer la simulation et décide de sa fin.

Définir les réglages du contrôleur dans une classe de données `Parameters` sans argument obligatoire, sérialisable en JSON. Le lanceur sauvegarde ces valeurs dans `collection.json`.

Pour ajouter des compteurs propres au jeu, fournir `Diagnostics(game)` dans `diagnostics.py`. La boucle appelle `observe(game)` après chaque pas et additionne les valeurs numériques de `result(game)` sur les épisodes.

La graine de collecte permet de tirer sans remise une paire de graines par épisode. L’une initialise le jeu et figure dans le NPZ. L’autre pilote les choix du contrôleur. Son tirage reste indépendant de la durée des épisodes précédents. Un nouveau contrôleur est créé à chaque épisode.
