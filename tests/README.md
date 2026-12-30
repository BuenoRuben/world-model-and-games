# Lire et lancer les tests

Depuis la racine du dépôt, après `uv sync --locked`, choisir la portée de la vérification.

| Commande | Ce qu'elle vérifie |
|---|---|
| `uv run pytest` | Toute la suite |
| `uv run pytest tests/test_entrainer_autoencodeur.py` | Boucle d'entraînement commune et mémorisation pixel par pixel de quatre motifs de 8 × 8, chacun appris séparément |
| `uv run pytest tests/test_evaluer_autoencodeur.py tests/test_lanceur_entrainement.py` | Métriques, archivage et évaluation finale facultative |
| `uv run pytest tests/test_entrainer_dynamique.py tests/test_lanceur_dynamique.py` | Apprentissage de la dynamique, bruit selon le mode du modèle, modes du lanceur et rechargement d'un world model |
| `uv run pytest tests/test_dynamique_sequentielle.py` | Ordre de lecture de RNN, GRU et Transformer, masque causal, mémoire remise à zéro, rechargement, réencodage selon `pas_latents` et réglages refusés |
| `uv run pytest tests/test_activations.py` | Paramètres des activations de PyTorch écrits dans le TOML, et réglages refusés |
| `uv run pytest tests/test_dropout.py` | Dropout et bruit coupés en évaluation, noms des poids conservés et réglages refusés |
| `uv run pytest tests/test_early_stopping.py tests/test_metrique_simulation_exacte.py` | Époque gardée selon la métrique choisie, et score des parties rejouées |
| `uv run pytest tests/test_optimisation.py` | Paramètres de l'optimiseur, baisse du learning rate et gel de l'AE |
| `uv run pytest tests/test_melange_episodes.py` | Batchs qui mélangent plusieurs parties de la même partition |
| `uv run pytest tests/test_losses.py` | Somme pondérée des losses et cohérence entre latent prédit et latent encodé |
| `uv run pytest tests/test_deroulement.py` | Pas enchaînés dans le latent ou passage par l'image pendant une simulation |
| `uv run pytest tests/test_entrainer_latent.py` | Séquences de plusieurs pas et losses quand la dynamique repart de ses latents |
| `uv run pytest tests/test_ponderation.py` | Importance de chaque pas dans la prédiction et la cohérence |
| `uv run pytest tests/test_latent_2d.py` | Points dessinés par architecture, carte de la mémoire, flèche et modèles refusés |
| `uv run pytest tests/test_latent_interactif.py` | Déplacement du point du latent, pause et niveaux de gris |
| `uv run pytest tests/test_simulation.py` | Fenêtre glissante, arrondi et touches de la simulation autonome |
| `uv run pytest tests/test_fenetre_simulation.py` | Clavier, fermeture et affichage de la fenêtre de simulation |
| `uv run pytest tests/test_autoencodeur.py` | Encodage séparé, configuration, reconstructions et gradients de la BCE |
| `uv run pytest tests/environments/test_contrat_rendu.py` | Format des images de chaque jeu |
| `uv run pytest tests/environments/pong` | Rendu, commandes, collisions et matchs du jeu de raquettes |

Le [test de relecture sans images](environments/pong/test_enregistrement.py) tire les commandes avec la graine 123 et initialise Pong avec la graine 17. Avec `sauvegarder_images = false`, il joue sans fenêtre, vérifie l’absence des images en mémoire dans l’enregistreur et dans le NPZ, puis recalcule la partie. Il compare les pixels après 10, 20, 30, 40 et 50 pas. L’image initiale porte le numéro 0. Les [tests du format et de la visionneuse](test_enregistrement.py) utilisent un jeu fictif sans simulateur.

Ajouter `-v` pour voir les noms de cas. Par défaut, un point représente un succès et un F, un échec.

Les [tests généraux de collecte](test_collecte.py) vérifient les graines et les fréquences de touches. Le dénominateur est le nombre total de pas, même quand les épisodes sont de durées différentes. Les valeurs invalides de `collecte.episodes` sont couvertes dans [test_config.py](test_config.py).

Les [quatre tests de collecte par environnement](environments/test_contrat_collecte.py) sont exécutés pour chaque jeu détecté. Ils lisent son `tests/environments/<jeu>/config.toml`, utilisent la graine 42 et écrivent dans des dossiers temporaires. Ils comparent deux collectes, rejouent un épisode sans images et interdisent l’ouverture d’une fenêtre Pygame. Le test d’archivage lance deux épisodes avec la graine 17 et vérifie les cinq fichiers de suivi et leurs données à partir des NPZ.

Pour [le contrôleur de Pong](environments/pong/test_controleur.py), les probabilités fixées à 0 ou 1 isolent chaque choix. Quand les centres coïncident et que le suivi est forcé, chaque raquette doit recevoir une direction. Les deux sens sont acceptés.

Les [statistiques propres à Pong](environments/pong/test_collecte.py) distinguent les rebonds des remises en jeu et identifient les matchs terminés à la limite des pas.

Pour la préparation des datasets, [test_partition_dataset.py](test_partition_dataset.py) contrôle la répartition des épisodes et [test_dataset.py](test_dataset.py) vérifie le vocabulaire, les fenêtres, le cache et les tenseurs fournis au modèle sur des images de référence. Les [tests de nommage](test_experience.py) couvrent les collisions. Les [tests communs par environnement](environments/test_contrat_dataset.py) préparent deux épisodes et comparent les historiques, les commandes et les cibles aux enregistrements archivés, avec et sans sauvegarde des images.

Le [test spécifique à Pong](environments/pong/test_dataset.py) vérifie que les touches Z et S se compensent dans le jeu et que les deux restent présentes dans le dataset avec X.

Les [tests de compatibilité des formats](test_formats.py) rejouent un ancien NPZ sans images, lisent un dataset anglais et préparent une ancienne collecte avec une configuration archivée. Ils comparent les pixels, historiques et commandes aux valeurs attendues après francisation.

## Pourquoi deux contrôles du format par jeu ?

Une image peut être correcte au premier affichage et perdre une dimension après une commande. [Les tests communs](environments/test_contrat_rendu.py) examinent séparément `rendre()` après initialisation et l'image renvoyée par `avancer([])`. Rappeler `rendre()` dans le second test pourrait masquer un défaut de la valeur renvoyée par `avancer`.

Chaque image doit être un tenseur `uint8` de forme `(canaux, hauteur, largeur)`. Ses valeurs doivent rester dans la plage déclarée par le jeu. Une image toute noire peut être valide. Le nombre d'objets visibles relève des scénarios propres à chaque jeu.

## Comment pytest trouve les jeux

[jeux_disponibles()](../utils/config.py) énumère les environnements lors de la collecte des tests. Pour chaque nom, pytest charge `tests.environments.<nom>.fabrique` et appelle `fabriquer_jeu()` pour créer une instance neuve par cas. Un jeu sans fabrique provoque une erreur explicite. Sans jeu, ce module ne déclare aucun test.

Pour le [jeu de raquettes](../environments/pong/README.md), [config.toml](environments/pong/config.toml) fixe les dimensions, le score cible et la graine. [fabrique.py](environments/pong/fabrique.py) lit cette configuration à chaque création de match. Les scénarios restent reproductibles même si le joueur modifie `pipeline.toml`. [conftest.py](environments/pong/conftest.py) expose cette même fabrique aux tests qui demandent le paramètre `jeu`.

Les tests de [configuration](test_config.py) vérifient séparément le chargement du TOML. Les tests de [la classe abstraite](test_base.py) utilisent un jeu fictif pour vérifier la construction de l'historique.
