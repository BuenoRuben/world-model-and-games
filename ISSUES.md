# Plan de travail

Chaque section propose une issue GitHub. Les sous-tâches peuvent devenir des PR indépendantes.

## 1. Socle du projet

- [ ] 1.1 Créer scripts/, utils/, environments/, tests/, data/ et results/. Ignorer les données et poids générés.
- [ ] 1.2 Initialiser pyproject.toml et uv.lock avec pytest et flake8.
- [ ] 1.3 Charger pipeline.toml depuis utils/ et tester les erreurs de configuration (historique nul, proportions incohérentes, jeu inconnu).
- [ ] 1.4 Lancer les deux contrôles sur chaque PR vers main avec GitHub Actions.
- [ ] 1.5 Sauvegarder la configuration et la graine dans results/ pour chaque expérience.

## 2. Premier jeu et interface commune

Les tâches 2.1 et 2.2 sur les enregistrements ont été transférées à [l'issue #3](https://github.com/BuenoRuben/world-model-and-games/issues/3).

- [x] Définir l'interface visuelle commune et tester les images après initialisation et après une commande.
- [x] 2.3 Produire des matchs reproductibles hors écran en 64 × 48 binaire, score compris.
- [x] 2.4 Tester collisions, limites, remise en jeu et reproductibilité.
- [x] 2.5 Ajouter une vue agrandie et les commandes clavier pour les deux joueurs.

## 3. Collecte et préparation des données

- [x] Enregistrer T commandes et, par défaut, T + 1 images lisibles sans simulateur. Permettre aussi de recalculer les images à partir des commandes, de la graine et des réglages.
- [x] 3.1 Enregistrer un match manuel et vérifier visuellement la synchronisation image/commande.
- [x] 3.2 Générer des épisodes hors écran avec un contrôleur probabiliste orienté vers la balle, sans retard.
- [x] 3.3 Inspecter les durées, commandes et contacts de la [première collecte de 1 000 épisodes](environments/pong/README.md#première-collecte).
- [x] 3.4 Répartir les épisodes complets entre entraînement, validation et test (80/10/10), en gardant les graines répétées dans une seule partition.
- [x] 3.5 Construire les fenêtres de longueur configurable. Tester les historiques de 1, 2, 4 et 10 images sans franchir une fin de partie.
- [x] 3.6 Vérifier que seules les images et les commandes entrent dans le modèle.

## 3.5. Harmoniser le code en français

[Issue #13](https://github.com/BuenoRuben/world-model-and-games/issues/13), entre les étapes 3 et 4.

- [x] Franciser les noms du code, des paramètres, des scripts et des tests en conservant les noms des dossiers du projet, les anglicismes techniques et les interfaces des bibliothèques.
- [x] Utiliser les noms français dans les nouvelles archives et pouvoir relire les archives existantes.
- [x] Mettre à jour la documentation et vérifier les commandes et les tests.

## 4. Comment vérifier que la partie simulée reste jouable ?

On prend un échange enregistré. Après les deux premières images, le modèle reçoit uniquement les commandes de cet échange. On garde la vraie suite pour la comparaison.

Si la balle occupe 4 pixels sur 3 072 et que seule la balle disparaît, plus de 99,8 % des pixels restent corrects. Pourtant, la partie est injouable.

- [ ] 4.1 Tester les scores avant l'entraînement avec un écran noir et une image figée. L'écran noir révèle le poids du fond dans le score. L'image figée permettra de vérifier si le modèle fait mieux que recopier la dernière image.
- [ ] 4.2 Mesurer la distance en pixels entre la balle prédite et la vraie balle. Compter séparément les balles absentes ou dupliquées. Tester ces mesures sur des erreurs ajoutées à la main.
- [ ] 4.3 Vérifier si les raquettes suivent les commandes et si la balle change de direction au bon moment. Garder ces mesures propres à Pong dans son adaptateur.
- [ ] 4.4 Préparer un affichage côte à côte de la vraie partie et de la simulation après 1, 5, 15 et 30 pas. Indiquer combien d'échanges durent assez longtemps pour chaque comparaison. Réutiliser cet outil dès la première prédiction de l'étape 6.

## 5. Autoencodeur

- [x] 5.1 Construire un encodeur convolutif et un décodeur. Tester les dimensions à deux résolutions. [PR #23](https://github.com/BuenoRuben/world-model-and-games/pull/23)
- [ ] 5.2 Entraîner la reconstruction sur les images seules et mémoriser un mini-lot pour vérifier la chaîne.
- [ ] 5.3 Évaluer la conservation de la balle et des raquettes sur validation, en particulier lors des contacts.
- [ ] 5.4 Comparer deux tailles de représentation et sauvegarder le modèle retenu.
- [ ] 5.5 Figer les poids et mettre les latents en cache. Invalider le cache si les données ou les poids changent.
- [ ] 5.6 Tester un autoencodeur qui reçoit deux images consécutives empilées en canaux et reconstruit les deux dans l'ordre. Comparer à l'encodage séparé avec le même nombre total de valeurs latentes.
- [ ] 5.7 Inverser les images d'une paire et vérifier que le mouvement de la balle s'inverse dans les reconstructions.

## 6. Dynamique sans Transformer

Périmètre provisoire, à revoir avant de commencer.

- [ ] 6.1 Projeter les commandes et concaténer les latents dans l'ordre temporel avec longueur_historique = 2 par défaut.
- [ ] 6.2 Prédire le latent suivant par convolutions et mesurer l'erreur quadratique sur la cible encodée.
- [ ] 6.3 Vérifier que les poids de l'autoencodeur restent inchangés et que la cible future est inaccessible en entrée.
- [ ] 6.4 Décoder les prédictions et comparer à la copie de la dernière image.
- [ ] 6.5 Réinjecter les latents prédits sans accéder au jeu après l'amorce. Tester deux commandes opposées depuis le même historique.
- [ ] 6.6 Jouer au clavier dans la simulation et documenter les premières erreurs.
- [ ] 6.7 Comparer les historiques, puis les volumes de données à budget de mises à jour comparable.
- [ ] 6.8 Comparer les deux encodages sur les mêmes échanges et commandes. Pour l'encodage conjoint, prédire la représentation de la paire décalée d'un pas et afficher uniquement sa dernière image. Mesurer les erreurs de direction, la dérive après rebond et le temps de calcul.

## 7. Dynamique avec Transformer

Périmètre provisoire, à revoir avant de commencer.

- [ ] 7.1 Former les séquences de représentations et commandes avec leurs positions temporelles.
- [ ] 7.2 Ajouter le masque causal et tester l'absence de fuite depuis le futur.
- [ ] 7.3 Réutiliser les partitions, l'autoencodeur et les historiques de la version convolutive.
- [ ] 7.4 Comparer sur plusieurs graines la dérive, les réponses aux commandes, le nombre de paramètres, le temps d'entraînement et la latence.

## 8. Portabilité à un autre jeu

Périmètre provisoire, à revoir avant de commencer.

- [ ] 8.1 Choisir un deuxième jeu avec un format d'image ou des commandes différents.
- [ ] 8.2 Importer ses parties via un adaptateur et une section dans pipeline.toml.
- [ ] 8.3 Réentraîner les deux étapes sans dépendance aux règles de Pong.
- [ ] 8.4 Documenter les modifications nécessaires et les limites observées.

## 9. Simuler directement dans l'espace latent

Périmètre provisoire, à revoir avant de commencer.

Aujourd'hui, chaque image prédite est arrondie puis réencodée avant le pas suivant. Ici, on encode seulement l'image de départ. La dynamique reçoit ensuite ses propres latents, et le décodeur ne sert qu'à afficher.

- [ ] 9.1 Ajouter ce mode à la simulation, sans changer le mode actuel.
- [ ] 9.2 Préciser l'historique de latents en encodage séparé. En conjoint, un seul latent décrit déjà toute la fenêtre.
- [ ] 9.3 Mesurer les images exactes dans les deux modes sur les mêmes parties. L'arrondi en pixels efface aujourd'hui les petites erreurs, qui s'accumuleraient dans le latent.
- [ ] 9.4 Voir l'effet du poids de la loss de cohérence, qui demande au latent prédit d'être celui de la vraie image suivante.
- [ ] 9.5 Comparer la vitesse des deux modes.
