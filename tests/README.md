# Lire et lancer les tests

Depuis la racine du dépôt, après `uv sync --locked`, choisir la portée de la vérification.

| Commande | Ce qu'elle vérifie |
|---|---|
| `uv run pytest` | Toute la suite |
| `uv run pytest tests/environments/test_render_contract.py` | Format des images de chaque jeu |
| `uv run pytest tests/environments/pong` | Rendu, commandes, collisions et matchs du jeu de raquettes |

Le [test de relecture sans images](environments/pong/test_recording.py) tire les commandes avec la graine 123 et initialise Pong avec la graine 17. Avec `save_frames = false`, il joue sans fenêtre, vérifie l’absence des images en mémoire dans l’enregistreur et dans le NPZ, puis recalcule la partie. Il compare les pixels après 10, 20, 30, 40 et 50 pas. L’image initiale porte le numéro 0. Les [tests du format et de la visionneuse](test_recording.py) utilisent un jeu fictif sans simulateur.

Ajouter `-v` pour voir les noms de cas. Par défaut, un point représente un succès et un F, un échec.

Les [tests généraux de collecte](test_collection.py) vérifient les graines et les fréquences de touches. Le dénominateur est le nombre total de pas, même quand les épisodes sont de durées différentes. Les valeurs invalides de `collection.episodes` sont couvertes dans [test_config.py](test_config.py).

Les [quatre tests de collecte par environnement](environments/test_collection_contract.py) sont exécutés pour chaque jeu détecté. Ils lisent son `tests/environments/<jeu>/config.toml`, utilisent la graine 42 et écrivent dans des dossiers temporaires. Ils comparent deux collectes, rejouent un épisode sans images et interdisent l’ouverture d’une fenêtre Pygame. Le test d’archivage lance deux épisodes avec la graine 17 et vérifie les cinq fichiers de suivi et leurs données à partir des NPZ.

Pour [le contrôleur de Pong](environments/pong/test_controller.py), les probabilités fixées à 0 ou 1 isolent chaque choix. Quand les centres coïncident et que le suivi est forcé, chaque raquette doit recevoir une direction. Les deux sens sont acceptés.

Les [statistiques propres à Pong](environments/pong/test_collection.py) distinguent les rebonds des remises en jeu et identifient les matchs terminés à la limite des pas.

Pour la préparation des datasets, [test_dataset_split.py](test_dataset_split.py) contrôle la répartition des épisodes et [test_dataset.py](test_dataset.py) vérifie le vocabulaire, les fenêtres, le cache et les tenseurs fournis au modèle sur des images de référence. Les [tests de nommage](test_experiment.py) couvrent les collisions. Les [tests communs par environnement](environments/test_dataset_contract.py) préparent deux épisodes et comparent les historiques, les commandes et les cibles aux enregistrements archivés, avec et sans sauvegarde des images.

Le [test spécifique à Pong](environments/pong/test_dataset.py) vérifie que les touches Z et S se compensent dans le jeu et que les deux restent présentes dans le dataset avec X.

## Pourquoi deux contrôles du format par jeu ?

Une image peut être correcte au premier affichage et perdre une dimension après une commande. [Les tests communs](environments/test_render_contract.py) examinent séparément `render()` après initialisation et l'image renvoyée par `step([])`. Rappeler `render()` dans le second test pourrait masquer un défaut de la valeur renvoyée par `step`.

Chaque image doit être un tenseur `uint8` de forme `(channels, height, width)`. Ses valeurs doivent rester dans la plage déclarée par le jeu. Une image toute noire peut être valide. Le nombre d'objets visibles relève des scénarios propres à chaque jeu.

## Comment pytest trouve les jeux

[available_games()](../utils/config.py) énumère les environnements lors de la collecte des tests. Pour chaque nom, pytest charge `tests.environments.<nom>.factory` et appelle `make_game()` pour créer une instance neuve par cas. Un jeu sans fabrique provoque une erreur explicite. Sans jeu, ce module ne déclare aucun test.

Pour le [jeu de raquettes](../environments/pong/README.md), [config.toml](environments/pong/config.toml) fixe les dimensions, le score cible et la graine. [factory.py](environments/pong/factory.py) lit cette configuration à chaque création de match. Les scénarios restent reproductibles même si le joueur modifie `pipeline.toml`. [conftest.py](environments/pong/conftest.py) expose cette même fabrique aux tests qui demandent le paramètre `game`.

Les tests de [configuration](test_config.py) vérifient séparément le chargement du TOML. Les tests de [la classe abstraite](test_base.py) utilisent un jeu fictif pour vérifier la construction de l'historique.
