# World Model and Games

## Pourquoi simuler des jeux avec un modèle du monde ?

C’est en découvrant Oasis, inspiré de Minecraft, que j’ai eu envie de tenter l’expérience. Peut-on apprendre à simuler un jeu à partir des seules images et commandes de parties enregistrées ? L’intérêt d’un jeu, c’est qu’on peut tester le modèle en jouant directement dans ses prédictions.

On fournit quelques images pour démarrer, puis les commandes du joueur. À chaque pas, le modèle produit l'image suivante. Une fois la partie lancée, le jeu d'origine peut rester éteint.

Le même code doit pouvoir s'entraîner sur différents jeux. Pour ajouter un jeu, on décrit le format de ses images et de ses commandes et on fournit des enregistrements synchronisés. On commence par entraîner un modèle par jeu. La généralisation à un jeu jamais vu reste une question ouverte.

## Pourquoi être passé de Pong à un carré ?

Le projet a commencé avec Pong. Il travaille maintenant sur un jeu bien plus simple, un [carré](environments/carre/README.md) à déplacer avec les flèches dans une image de 5 × 5.

Pong restait trop complexe pour comprendre ce que le modèle apprend. Il faut décrire la position et la direction de la balle, les deux raquettes et le score. Deux ou trois latents n'y suffisent pas en pratique, et on ne peut donc pas dessiner tout l'espace latent. Le meilleur réglage essayé utilise 10 latents et donne 73,3 % d'images exactes sur 200 pas, en moyenne sur trois graines.

L'état du carré tient en deux nombres, sa colonne et sa ligne. Avec deux latents, on voit chaque position sur une carte, on peut toutes les tester et un entraînement dure quelques minutes. Pong reste jouable et entraînable, mais son développement est en pause.

### Pourquoi avoir commencé par Pong ?

J’ai choisi Pong pour sa simplicité. Deux raquettes et une balle suffisent pour tester si le modèle suit le mouvement, prédit les rebonds et répond aux commandes.

Dans [Projet-World-Model](https://github.com/BuenoRuben/Projet-World-Model), je suis parti de CarRacing-v3, avec des images RGB de 96 × 96 pixels et des pistes générées à chaque partie. Je soupçonne que j'avais trop peu de données et un réseau trop petit pour cette tâche. Augmenter sa capacité aurait aussi rallongé l'entraînement.

Avec Pong, une image en noir et blanc de 64 × 48 pixels suffit. On peut repérer à l’œil le moment où la balle disparaît ou repart dans la mauvaise direction.

## Deux apprentissages séparés

Cette démarche s'inspire de [*World Models* de David Ha et Jürgen Schmidhuber (2018)](https://worldmodels.github.io/). Les auteurs entraînent d'abord un autoencodeur variationnel pour compresser chaque image. Ils utilisent ensuite ces représentations et les actions enregistrées pour entraîner un réseau récurrent à prédire la distribution des représentations futures.

On reprend cette séparation avec des modèles plus simples. L'autoencodeur décrit ce qui est visible à un instant donné. Le modèle de dynamique apprend comment cette représentation évolue au fil des images et sous l'effet des commandes.

### 1. Représenter une image

```text
image t → encodeur → z_t → décodeur → reconstruction de l'image t
```

On entraîne ensemble l'encodeur et le décodeur, sans commandes. Pour Pong, on commence avec un autoencodeur convolutif déterministe et une loss binaire par pixel. Avant de figer les poids, on vérifie sur des parties inédites que la balle reste visible, y compris au contact d'une raquette. Le fond noir domine suffisamment l'image pour masquer cette erreur dans une moyenne.

### 2. Entraîner la dynamique à prédire la prochaine image

Deux positions successives donnent une indication sur la direction de la balle. Le [MLP](models/README.md#configurer-la-dynamique) reçoit les représentations de l'historique suivies de toutes les touches de la commande courante. Elle apprend ensuite avec l'autoencodeur, figé ou non selon son `gel`, voir [Choisir ce qui apprend](#choisir-ce-qui-apprend).

En **encodage séparé**, chaque image donne un vecteur. On les concatène dans l'ordre temporel et la dynamique prédit un vecteur pour la prochaine image.

En **encodage conjoint**, on empile les images sur l'axe des canaux. L'autoencodeur apprend à reconstruire tout l'historique dans l'ordre. Pour entraîner la dynamique, seule la nouvelle image contribue à la loss. Voici un exemple avec quatre images et la commande qui fait passer de F3 à F4.

```text
      [F0, F1, F2, F3]
              │
        Encodeur figé
              │
         Vecteur Z0
              │
          Dynamique  ◀── Commande courante
              │
      Vecteur prédit Z1
              │
        Décodeur figé
              │
    [F1', F2', F3', F4']
     └─────┬─────┘   │
       Écartées      ▼
                    Loss ◀── F4 réelle
```

Le gradient de la loss traverse le décodeur pour ajuster la dynamique. Les trois premières images décodées peuvent différer des images déjà observées. On conserve les originales dans l'historique.

Le Transformer causal viendra ensuite, avec les mêmes données, le même autoencodeur et le même historique. On pourra alors mesurer ce qu'apporte l'attention et ce qu'apporte simplement un historique plus long.

### Pourquoi figer l'autoencodeur ?

Si la balle disparaît après un rebond, on peut d'abord encoder puis décoder la vraie image qui suit le contact. Si la balle manque déjà dans cette reconstruction, on sait qu'il faut examiner l'autoencodeur. Si elle est bien visible, on peut comparer la représentation prédite à celle de la vraie image pour comprendre où la trajectoire dévie.

Les poids figés permettent aussi de comparer plusieurs dynamiques avec le même encodeur et le même décodeur.

Cette approche a une limite. Une représentation suffisante pour reconstruire une image peut perdre une information utile pour prédire la suite. Par exemple, si deux positions très proches de la balle donnent presque le même encodage, le modèle risque de mal estimer sa vitesse à partir des deux images. Si on observe ce problème, on pourra tester un ajustement conjoint de l'encodeur, de la dynamique et du décodeur, puis mesurer son effet sur plusieurs pas de simulation.

## Des enregistrements à la simulation

Une séquence contient T + 1 images et T commandes. La commande t fait passer de l'image t à l'image t + 1. Pour le jeu de raquettes, elle regroupe les touches des deux joueurs. Le score apparaît uniquement dans les pixels. Le modèle doit le prédire avec le reste de l'image, sans accès aux coordonnées, vitesses ou récompenses.

On sépare les épisodes avant de construire les fenêtres. `collecte.episodes` fixe le nombre d’épisodes complets (1 000 par défaut). Le nombre de transitions dépend de leur durée. Dans Pong, un épisode va du premier service à la victoire ou à la limite de pas.

Après l'amorce, le modèle effectue une **simulation autorégressive en images**. On arrondit la dernière image prédite aux valeurs du jeu, on retire la plus ancienne et on réencode la fenêtre mise à jour pour le pas suivant.

```text
[F0, F1, F2, F3]   + commande 3 → F4'
[F1, F2, F3, F4']  + commande 4 → F5'
[F2, F3, F4', F5'] + commande 5 → F6'
```

Seules les commandes sont fournies après l'amorce. Les vraies images suivantes servent à évaluer la simulation et à la comparer à la copie de la dernière image.

`Simulation` ([utils/simulation.py](utils/simulation.py)) s'utilise comme un jeu, avec les noms de touches de Pygame.

```python
from utils.simulation import Simulation, simuler_episode

simulation = Simulation.charger("pong", "essai")  # world model sauvegardé
simulation.reinitialiser(image)                   # uint8 (canaux, hauteur, largeur)
suivante = simulation.step(["z", "up"])           # uint8, réinjectée pour la suite

# Images réelles et simulées d'un match du dataset d'entraînement de la dynamique.
# Par défaut, le premier match du test.
reelles, simulees = simuler_episode("pong", "essai", split="validation", episode=3)
```

L'amorce répète l'image de départ pour remplir l'historique : aucun mouvement n'y est visible. Le modèle ne prédit pas la fin du match. `step` peut donc être appelé sans limite, et `simuler_episode` s'arrête avec les touches enregistrées.

### Repasser par une image ou rester dans le latent

![Avec 0, chaque latent part de la dernière image prédite. Avec 2, deux pas s'enchaînent dans le latent, puis une image est réencodée. Avec -1, seule l'image de départ est encodée.](Schemas/pas_latents.svg)

`simulation.pas_latents` choisit d'où part chaque pas.

| Valeur | Effet |
|---:|---|
| 0 (par défaut) | Chaque image prédite est arrondie puis réencodée. L'arrondi efface les petites erreurs |
| L > 0 | L pas partent du latent prédit, puis une image est réencodée |
| -1 | Seule l'image de départ est encodée. Les erreurs du latent s'accumulent |

Le réglage sert à `scripts.simuler`, à la [carte du latent](#voir-un-latent-de-2-dimensions) et à la [métrique d'early stopping](utils/custom/README.md). `--pas-latents` le remplace dans les deux commandes, et `simuler_episode` l'accepte en argument.

**Quelles images réencoder ?** Avec plusieurs images d'historique et un encodage conjoint, chaque latent redonne toute la fenêtre, y compris les images anciennes. Par défaut, `simulation.fenetre_decodee = false` garde la nouvelle image prédite à chacun des derniers pas. Avec `true` (`--fenetre-decodee`), on réencode la fenêtre entière redonnée par le dernier latent. Les images anciennes ne sont justes que si le modèle a appris à les reconstruire, avec `losses.reconstruction`. Ce choix ne change rien avec une seule image d'historique ou en encodage séparé.

`pas_latents` fonctionne avec tout modèle déjà entraîné. Mais un modèle entraîné sur un seul pas supporte mal d'enchaîner ses latents, voir [comment l'apprendre](#apprendre-à-enchaîner-des-pas-dans-le-latent) : sur le carré en 10 × 10, un seul pas dans le latent suffit à faire passer un modèle de 99,9 à 64 % d'images exactes. Toutes les images restent décodées pour être affichées, donc le gain de vitesse est limité.

### Jouer dans la simulation

```bash
uv run python -m scripts.simuler --modele essai
```

Donner à `--modele` le nom d'un dossier de `results/<jeu>/world_models/`. Le vrai jeu dessine l'image de départ, puis ne sert plus : chaque image affichée est une prédiction. Les touches sont celles du [jeu à deux](#jouer-à-traverse). Une touche inconnue du modèle est ignorée et signalée une fois dans le terminal.

Le modèle ne prédit pas la fin du match, la simulation continue donc après le dernier point. Le bouton Quitter, Échap ou la croix ferment la fenêtre. Le calcul se fait sur processeur par défaut, `--device cuda` utilise la carte graphique.

### Voir un latent de 2 dimensions

```bash
uv run python -m utils.latent_2d --modele essai
```

**Uniquement pour les modèles avec `dimension_latente = 2`.** Les deux valeurs servent directement de coordonnées, sans projection. Le script refuse les autres dimensions. Le jeu vient de `pipeline.toml`, ou de `--jeu`.

La simulation est à gauche et se joue au clavier. À droite, chaque point est un état vu dans les 100 premières parties d'entraînement. Le rouge augmente avec la colonne moyenne des pixels allumés, le bleu avec leur ligne. Un trait relie deux états successifs si l'image a bougé d'un pixel au plus. Un trait long montre donc deux états voisins à l'écran que le modèle a éloignés. Le cercle blanc montre le latent d'où partira le prochain pas. Avec `--pas-latents -1`, on le voit dériver s'il s'écarte des états connus.

**Déplacer le point à la souris**

```bash
uv run python -m utils.latent_2d --modele essai --pas-latents -1 --interact
```

Attraper le cercle blanc et le glisser : la partie attend et l'image est décodée en direct. En relâchant, le jeu reprend depuis ce latent. Avec `pas_latents = 0`, l'image est réencodée aussitôt et le latent choisi est oublié : un avertissement le rappelle. Un autre signale un AE qui ne reconstruit pas ses images, par exemple entraîné avec la seule loss de prédiction. L'image décodée ne correspond alors pas aux points de la carte.

Deux boutons sont toujours présents. **Pause** arrête la partie, mais on peut encore déplacer le point. **Niveaux de gris** (`--gris` au lancement) montre la sortie du décodeur avant l'arrondi. La cadence vient de `fps` dans `[jeux.<jeu>]`, ou de la collecte si cette section manque.

## Préparer le projet

Avec Python 3.12 et uv, exécuter ces commandes à la racine du dépôt.

```bash
uv sync --locked
uv run python -c "from utils.config import charger_config; print(charger_config()['experience'])"
uv run flake8 .
```

`charger_config()` lit [pipeline.toml](pipeline.toml) même si le script est lancé depuis un autre répertoire. La fonction vérifie le jeu sélectionné, la longueur de l'historique et les proportions des trois ensembles de données.

Un jeu est reconnu quand son nom correspond à un sous-dossier direct de `environments/`. Les dossiers dont le nom commence par un point ou un tiret bas sont ignorés. Un jeu sans paramètres peut se passer de section.

La commande `uv run pytest` utilise le mode compact par défaut. Chaque point représente un succès et chaque `F` un échec. Les détails des échecs restent visibles. GitHub Actions lance Flake8 et pytest sur les PR vers `main` et les envois sur cette branche.

## Essayer les jeux simples

`uv run python -m scripts.jouer` ouvre le jeu choisi par `jeu` dans `[experience]`.

- `carre` : un [carré](environments/carre/README.md) à déplacer avec les flèches, dans une image de 5 × 5 par défaut. C'est le jeu sur lequel le projet travaille actuellement.
- `pendule` : un [pendule](environments/pendule/README.md) qui bascule sans ralentir. Espace le ramène à gauche.

Changer de jeu demande aussi sa section `[jeux.<jeu>]`. Copier `environments/<jeu>/pipeline.toml` à la place de `pipeline.toml` pour reprendre des réglages testés.

## Jouer à Traverse

Depuis la racine du dépôt, copier `environments/pong/pipeline.toml` à la place de `pipeline.toml` pour choisir `jeu = "pong"` dans `[experience]` et lancer le jeu à deux.

```bash
uv sync --locked
uv run python -m scripts.jouer
```

Le match commence à l'ouverture de la fenêtre. Z et S déplacent la raquette gauche, les flèches haut et bas déplacent celle de droite. Deux directions opposées immobilisent la raquette. Une frappe sur une extrémité oriente le retour vers cette extrémité. Au centre, la balle garde sa direction verticale.

Le premier service part toujours vers la gauche. Après chaque point, une barre apparaît en haut de l'image du joueur qui marque et la balle repart du centre vers lui. Le premier à trois points gagne. Le score final reste affiché jusqu'à la fermeture de la fenêtre.

Dans `[jeux.pong]`, `points_victoire` fixe le seuil de victoire. À 10 FPS, chaque pas dure 100 ms à l'écran. Chaque raquette avance au maximum d'un pixel par pas. La balle se déplace d'un pixel sur chaque axe. Modifier `fps` change le rythme sans changer le calcul d'une transition. Le paramètre `echelle` agrandit la fenêtre sans modifier la résolution du tenseur.

### Simuler sans fenêtre

```python
from environments.pong.jeu import Pong
from utils.config import charger_config

jeu = Pong(charger_config())
historique = jeu.reinitialiser(graine=42)
image, termine = jeu.avancer(["z", "down"])
entrees = jeu.encoder_entrees(["z", "down"])
```

Les quatre booléens suivent l'ordre Z, S, haut, bas. La première image est répétée dans l'historique sans avancer le jeu. Les 6 premières lignes des 48 pixels de hauteur contiennent le score. Le match se termine (`termine = True`) au point gagnant ou après `max_pas_episode` pas (3 000 par défaut).

## Enregistrer et revoir un match

Lancer `uv run python -m scripts.jouer --enregistrer`. Le jeu affiche le chemin du fichier NPZ à la fin du match, y compris si la limite de pas est atteinte. Fermer la fenêtre avant la fin abandonne la capture.

Remplacer le chemin dans `uv run python -m scripts.relire data/pong/mon_match.npz --fps 10` par celui affiché. La lecture démarre en pause. Cliquer sur la valeur des FPS pour saisir un entier de 1 à 9 999. Entrée ou un clic à côté valide la saisie, Échap l’annule. Les boutons − et + modifient la vitesse de lecture par pas de 1 FPS (minimum 1), sans modifier le fichier. Les flèches gauche et droite changent de pas, Espace lance ou suspend la lecture et Échap ferme la fenêtre. Le bandeau sous les images indique le pas, la graine, les touches et les raccourcis. Cliquer sur la barre de progression ou faire glisser le curseur pour se placer sur un pas et mettre la lecture en pause. Les touches affichées font passer de l’image de gauche à celle de droite. Cliquer sur leur encadré copie toute la commande du pas dans le presse-papiers. Si la liste déborde, la molette permet de la parcourir. Ces deux gestes mettent la lecture en pause. La visionneuse accepte les images binaires à un canal.

Le match enregistré contient le jeu (`jeu`), ses réglages (`reglages`), la graine (`graine`), la version du format NPZ (`version = 2`) et les commandes (`commandes`). Chaque pas conserve la liste des touches, y compris celles que le jeu ignore. Une liste vide représente un pas sans touche.

Le code, les paramètres et les fichiers suivent le vocabulaire français de ce README. Les noms des dossiers du projet (`environments`, `data`, `results`, `scripts`, `utils`, `tests`), les anglicismes techniques établis (`dataset`, `split`, `batch`, `cache`, `FPS`) et les noms imposés par les bibliothèques sont conservés. Par exemple, les touches `up` et `down` restent les noms renvoyés par Pygame. Les scripts sont désormais `scripts.jouer`, `scripts.relire`, `scripts.collecter` et `scripts.preparer_dataset`.

Dans [pipeline.toml](pipeline.toml), la section `[enregistrement]` accepte deux modes.

- `sauvegarder_images = true` (par défaut) ajoute `images`, les T + 1 images uint8 au format temps, canaux, hauteur, largeur. La visionneuse peut alors fonctionner sans le jeu.
- `sauvegarder_images = false` économise la place des images. À l’ouverture, `Enregistrement.rendre()` recalcule les images avec les paramètres enregistrés. Cette option suppose un moteur déterministe compatible. La version du format ne garantit pas que la physique du jeu reste identique après une mise à jour.

## Collecter des épisodes

Depuis la racine, lancer `uv run python -m scripts.collecter`. Le jeu et la graine viennent de `[experience]`, la quantité de `[collecte]`, le niveau des joueurs de `[collecte.pong]` et le stockage des images de `[enregistrement]`. La collecte utilise le [contrôleur de Pong](environments/pong/README.md#commandes-automatiques) sans fenêtre ni attente entre les pas.

Deux dossiers portent le même identifiant de lancement. L’option `--nom essai` choisit leur nom. Par défaut (`_defaut`), le nom est la date et l’heure à la minute (par exemple `20261222_0930`). Un suffixe `-1`, `-2`, etc. évite d’écraser une collecte ou ses résultats existants.

- `data/pong/collections/<identifiant>/` contient les épisodes numérotés à partir de `000001.npz` et le fichier `manifeste.json` avec leurs graines et leurs durées en pas. Chaque fichier s’ouvre avec `scripts.relire`.
- `results/<identifiant>/` contient `pipeline.toml`, `metadonnees.json` et `collecte.json`. Ce dernier archive les paramètres effectifs du contrôleur, y compris les touches supplémentaires.

Le bilan `bilan.json` dans le dossier de résultats indique les durées en pas, les octets des NPZ, le temps de simulation et d’écriture des épisodes, et la fréquence de chaque touche observée (fraction des pas, touches simultanées incluses). Pour Pong, `contacts` compte les rebonds sur les raquettes hors remises en jeu. `limite_atteinte` compte les épisodes terminés sans victoire. Ils sont conservés.

## Préparer les partitions

Lancer `uv run python -m scripts.preparer_dataset --collecte <identifiant> --nom essai` avec le nom ou le chemin d'une collecte existante. Les fractions et `dataset.graine_split` de `pipeline.toml` fixent le partage reproductible. Les épisodes sont pris dans l’ordre du manifeste, mélangés avec la graine du split, puis répartis selon les plus grands restes pour conserver tous les épisodes. Réordonner le manifeste peut modifier les partitions. Les références répétées à un fichier sont refusées. Plusieurs épisodes ayant la même graine sont regroupés dans une seule partition. Les limites des partitions se placent aux frontières de groupe les plus proches des tailles souhaitées, ce qui peut modifier les proportions. Avec seulement un ou deux épisodes, la totalité est affectée à l’entraînement et les partitions de validation et de test restent vides.

Le dossier `data/pong/datasets/essai/` conserve la configuration et `partitions.json` avec les références aux NPZ. Le même système de nommage que la collecte s'applique. Aucun épisode n'appartient à plusieurs partitions. Le dossier contient également `commandes/` avec un tableau booléen compressé par épisode. Le vocabulaire commun à toutes les touches nommées de Pygame et aux touches observées est trié puis archivé dans `partitions.json`. Les touches inconnues du jeu restent représentées, y compris les pressions simultanées.

Les enregistrements NPZ et les partitions de version 1 (clés anglaises), ainsi que les anciens manifestes et configurations TOML, restent lisibles. Les nouvelles archives utilisent les noms français et les versions NPZ et partitions 2. Elles sont écrites dans les dossiers `data/` et `results/`. Pour préparer une ancienne collecte, utiliser son identifiant ou son chemin d'origine. Pour lire un dataset existant, passer directement son dossier à `DatasetEpisodes` avec la partition `entrainement`, `validation` ou `test`.

Le même dataset fournit les entrées des deux apprentissages.

```python
from pathlib import Path
from utils.dataset import DatasetEpisodes

dataset = DatasetEpisodes(Path("data/pong/datasets/essai"), "entrainement")
historique, commande, cible = dataset[0]
```

Les anciens TOML restent lisibles. Si les deux sections indiquent une longueur, `dataset` est prioritaire sur `dynamique`.

Chaque transition donne H images d'entrée (H = `dataset.longueur_historique` de la préparation), la commande qui produit l'image suivante et cette image cible. Les formes sont (H, C, hauteur, largeur), (nombre de touches,) et (C, hauteur, largeur). Au début de chaque épisode, les images manquantes sont remplacées par son image initiale. L'autoencodeur pourra utiliser l'historique ou l'image cible. Les commandes et les pixels sont stockés en booléens et uint8, puis convertis en float32 pour le modèle, avec les pixels normalisés entre 0 et 1.

Le lecteur décompresse un épisode lors de son premier accès, ou le rejoue si ses images n'ont pas été enregistrées. Il libère le cache en changeant d'épisode. La préparation conserve les mêmes références pour tous les apprentissages. Pour la première collecte de 1 000 épisodes, le dataset comporte 285 342 transitions, dont 227 688 pour l'entraînement, 28 542 pour la validation et 29 112 pour le test. Les 133 touches donnent 0,68 Mo de commandes compressées supplémentaires. Les images restent dans les NPZ de la collecte (8,30 Mo).

## Construire un autoencodeur

[Comparer les dimensions des deux modes et essayer le modèle](models/README.md).

Par défaut, `autoencodeur.encodage = "conjoint"` empile les T images de C canaux dans l’ordre temporel. La première convolution reçoit T × C canaux et le décodeur en restitue autant avec `"auto"`. Les couches intermédiaires et la dimension latente restent celles du TOML. Avec `"separe"`, le même réseau traite chaque image indépendamment.

Pour deux images monochromes de Pong, on obtient un vecteur de 256 valeurs en conjoint et deux vecteurs de 256 en séparé. Les deux modes reconstruisent les deux images. Exemple depuis la racine avec les réglages par défaut.

```python
import torch
from models.autoencoders import AutoencodeurConvolutif
from utils.config import charger_config

config = charger_config()
ae = AutoencodeurConvolutif((1, 48, 64), config["autoencodeur"], longueur_historique=2)
images = torch.zeros(2, 1, 48, 64)
print(ae.encoder(images).shape)  # torch.Size([256])
reconstruction = ae(images)
print(reconstruction.shape)     # torch.Size([2, 1, 48, 64])
loss = torch.nn.BCELoss()(reconstruction, images)
```

Avec un `DatasetEpisodes`, utiliser `dataset.forme_image` et les historiques déjà normalisés. Le lanceur utilise la longueur enregistrée dans le dataset préparé. Pour la changer, préparer un nouveau dataset. La reconstruction conserve les axes du batch et du temps. La loss porte sur tous les pixels de tout l’historique. Les poids sont initialisés aléatoirement. L'interface `Auto_Encoder` enchaîne `encoder` puis `decoder`. La sigmoid configurée en sortie du décodeur fournit directement les intensités entre 0 et 1 pour `BCELoss`, y compris quand les pixels du jeu vont de 0 à 255.

Les cinq listes de chaque bloc doivent avoir la même longueur, comme la liste facultative [`dropout`](models/README.md#ajouter-du-dropout). Le dernier canal du décodeur accepte `"auto"`. Voir les [activations disponibles](models/README.md#choisir-les-activations). Dans chaque bloc, `activation_linear` s'applique après la projection linéaire. Pour retirer les convolutions, vider ces listes dans les deux blocs, `dropout` compris. Pour la BCE dans ce cas, régler `activation_linear = "sigmoid"` dans le décodeur puisque sa projection devient la sortie.

## Entraîner et évaluer les modèles

Dans `pipeline.toml`, donner à `entrainement.dataset` le nom d'un dossier préparé sous `data/<jeu>/datasets/`. Pour le dataset créé avec `--nom essai`, choisir `dataset = "essai"`. Les partitions d'entraînement et de validation doivent contenir des transitions. Lancer depuis la racine du dépôt.

```powershell
uv run python -m scripts.entrainer
```

Avec `--config chemin/pipeline.toml`, les dossiers de données et de résultats sont relatifs à ce fichier. La graine d'entraînement fixe l'initialisation et le mélange, indépendamment du split. Le choix `device = "auto"` utilise CUDA si disponible, sinon le CPU. On peut imposer `cpu` ou `cuda`. Les noms courts d'optimiseurs sont `adam`, `adamw` et `sgd`, voir [Régler l'optimiseur](#régler-loptimiseur).

Un batch de 64 points avec deux images d'historique contient 128 images, répétitions comprises. La longueur de l'historique vient du dataset préparé. À chaque époque, on mélange les épisodes puis les transitions de chacun. Un batch vient donc presque toujours d'un seul épisode. `entrainement.episodes_melanges = K` charge K épisodes ensemble et mélange toutes leurs transitions : les batchs sont plus variés, mais K épisodes occupent la mémoire. Ils viennent toujours de la partition d'entraînement. Un batch peut se terminer sur un autre groupe, chaque historique reste dans son match. L'AE reconstruit uniquement les historiques.

Avec `entrainement.charger_en_memoire = true`, chaque partie d'entraînement et de validation reste en mémoire après sa première lecture, au lieu d'être relue à chaque époque. Les données et leur ordre ne changent pas. C'est utile si le dataset tient en mémoire : 280 Mo pour le pendule. Par défaut, `false`.

La dynamique apprend ensuite à travers l'AE. Si l'encodeur et le décodeur ont un gel de 1, seuls ses poids changent. Voir [Équilibrer les losses](#équilibrer-les-losses).

`mode` dit d'où viennent les poids de l'AE et de la dynamique, et [`gel`](#choisir-ce-qui-apprend) dit ce qui apprend.

| AE | Dynamique | Effet |
|---|---|---|
| `creation` | `creation` | Entraîner les deux, l'AE d'abord seul si un de ses gels dépasse 0 |
| `chargement` | `creation` | Entraîner une nouvelle dynamique, et adapter les parties de l'AE non gelées |
| `chargement` | `chargement` | Reprendre l'entraînement des parties non gelées. Si tout est gelé, évaluer avec `--test-final`. `--validation` évalue sans jamais entraîner |
| `creation` | `chargement` | Avec tous les gels à 1, seul l'AE est entraîné : un avertissement signale que la dynamique ne connaît pas ses latents. Sinon, les parties non gelées apprennent à fonctionner ensemble |

La validation a lieu avant la première mise à jour et après chaque époque. Pour évaluer une configuration retenue, ajouter `--test-final` au lancement. Seul ce mode consulte la partition de test, une fois avec les meilleurs poids de validation.

Pour réutiliser un réseau, choisir `mode = "chargement"` et son nom exact dans sa section. Si les deux réseaux sont chargés, la dynamique exige l'AE de son entraînement. `--validation` affiche les métriques sans rien entraîner ni modifier. `--test-final` aussi, si tous les gels valent 1. Le dataset courant doit partager le jeu, les dimensions, la longueur d'historique, la plage de pixels et, pour la dynamique, les touches. Un avertissement signale un dataset ou une collecte différents, car des exemples évalués ont pu servir à l'entraînement. Voir aussi le [chargement Python](models/README.md#recharger-un-modèle-nommé).

En création, `autoencodeur.nom` réserve un dossier dans `results/<jeu>/autoencodeurs/`. La valeur `_defaut` utilise la date et l’heure. Les collisions donnent les suffixes `-1`, `-2`, etc. Le dossier contient les résultats et un seul fichier `poids.pt`.

La dynamique suit la même règle dans `results/<jeu>/dynamiques/`, avec ses seuls poids. Le dossier de même nom dans `results/<jeu>/world_models/` contient `modele.json`, qui désigne l'AE et la dynamique à assembler. Pour un nouvel AE avec une ancienne dynamique, ce dossier prend le nom de l'AE.

L’arrêt anticipé est systématique. L’époque 0 sert de référence. Dès l’époque 1, chaque baisse stricte de la BCE ou MSE de validation selon la fonction choisie dans `[losses]` remplace les poids du modèle en cours d'entraînement et remet le compteur à zéro. L’entraînement s’arrête après `patience` époques consécutives sans amélioration (5 par défaut), au plus tard à `epochs`. Avec une patience de 2 et les pertes 0,4 puis 0,3 puis 0,3 puis 0,35, l’entraînement s’arrête à l’époque 4 et conserve l’époque 2.

`dynamique.metrique_early_stopping` remplace la loss par une [métrique personnalisée](utils/custom/README.md) pour guider la patience et choisir l'époque gardée. Avec `utils.custom.metrique_simulation_exacte.simulation_exacte`, c'est la part d'images entièrement justes en rejouant les parties de validation. Son score s'ajoute à `metriques.csv`, et la loss départage les époques à égalité. Les gradients viennent toujours de `[losses]`. L'AE appris seul garde la loss.

### Entraîner un modèle à mémoire

Avec une section `[sequence]`, le lanceur entraîne un seul réseau à la place de l'AE et de la dynamique. Il reçoit les touches et dessine les images, sans jamais en voir une. Sa mémoire, 2 valeurs pour le pendule, doit donc retenir tout ce qui compte, comme le sens du mouvement.

```text
état de départ appris ──décodeur──> image 0
mémoire + touche 0 ──GRU──> mémoire 1 ──décodeur──> image 1, etc.
```

Copier [environments/pendule/pipeline_rnn.toml](environments/pendule/pipeline_rnn.toml) à la place de `pipeline.toml`, puis lancer `uv run python -m scripts.entrainer`. Ces réglages de départ ne donnent pas encore un bon modèle, voir la [documentation du pendule](environments/pendule/README.md#modèle-à-mémoire). `--test-final` fonctionne aussi, mais pas encore `--validation`.

- `classe` choisit l'architecture par son chemin, et `classe_params` lui donne ses paramètres. `RNN` et `GRU` sont fournis. Pour en ajouter une, voir [Écrire son modèle à mémoire](utils/custom/README.md#écrire-son-modèle-à-mémoire).
- `batch_size` compte des parties entières. Elles doivent toutes avoir la même longueur, ce qui exclut Pong pour l'instant.
- `[sequence.decodeur]` règle les couches denses qui dessinent l'image.
- `losses.prediction.fonction` est la seule loss. Le bruit, les gels et les autres réglages de l'AE sont ignorés.

Les résultats vont dans `results/<jeu>/sequences/<nom>/`. Pour recharger le modèle :

```python
from models.chargement import charger_sequence

modele, meta = charger_sequence(jeu="pendule", nom="essai")
images = modele(commandes)  # (parties, T, touches) -> (parties, T + 1, C, H, W)
```

### Choisir ce qui apprend

Un AE entraîné seul apprend à redessiner les images, sans savoir que la dynamique devra prédire ses latents. Avec 2 latents, l'AE du pendule reconstruisait très bien les images, mais la dynamique n'arrivait pas à prédire la suite. On peut donc faire apprendre plusieurs parties ensemble. Chacune a son `gel`, dans sa propre section : `[autoencodeur.encodeur]`, `[autoencodeur.decodeur]` et `[dynamique]`.

| Gel | Pendant l'entraînement avec la dynamique |
|---:|---|
| 0 | La partie apprend normalement |
| 0,9 | Elle apprend 10 fois moins vite |
| 1 | Elle ne change pas |

Le learning rate de chaque partie est multiplié par `1 − gel`. Celui de l'encodeur et du décodeur part de `autoencodeur.learning_rate`. On ne réduit pas les gradients, car Adam les normalise et l'effet serait presque nul. L'optimiseur, les époques et la patience sont ceux de `[dynamique]`. L'arrêt anticipé et les meilleurs poids suivent la prédiction, et `train_loss` ne compte qu'elle. Si l'AE apprend, sa reconstruction peut s'ajouter à la loss, voir [Équilibrer les losses](#équilibrer-les-losses).

- **Nouvel AE :** il apprend d'abord seul si le gel de l'encodeur ou du décodeur dépasse 0. Sinon, on figerait des poids aléatoires.
- **Nouvelle dynamique :** son gel doit valoir 0, pour la même raison.
- **Sans réglage :** l'encodeur, le décodeur et une dynamique chargée ont un gel de 1.

#### Reprendre un modèle

Pour continuer l'entraînement du modèle `essai` en gardant son décodeur :

```toml
[autoencodeur]
mode = "chargement"
nom = "essai"

[autoencodeur.encodeur]
gel = 0

[autoencodeur.decodeur]
gel = 1

[dynamique]
mode = "chargement"
nom = "essai"
gel = 0
```

Mettre dans `autoencodeur.nom` l'AE du modèle, indiqué dans son `modele.json`. Le résultat va dans un nouveau dossier, ici `essai-1`, et l'original reste intact. Les poids de départ gardent leur place si aucune époque ne fait mieux sur la validation. L'architecture et `predict_delta` viennent du modèle chargé, pas du TOML courant. Le dossier de la dynamique garde les réglages de la reprise dans `pipeline-reprise.toml`, car son `pipeline.toml` décrit l'architecture d'origine. L'état de l'optimiseur n'étant pas sauvegardé, Adam repart de zéro.

Pour comparer plusieurs dynamiques avec un même AE, garder l'encodeur et le décodeur à 1.

### Équilibrer les losses

![L'encodeur, la dynamique et le décodeur apprennent ensemble. La prédiction compare l'image prédite à la vraie image suivante. La reconstruction compare l'image de départ à sa version encodée puis décodée. La cohérence compare le latent prédit à celui de la vraie image suivante.](Schemas/losses.svg)

Trois losses peuvent s'additionner, chacune avec son coefficient `lambda`. À 0, la loss n'est pas calculée.

| Section | Compare | `lambda` par défaut |
|---|---|---:|
| `losses.prediction` | L'image prédite et la vraie image suivante | 1 |
| `losses.reconstruction` | L'historique et sa version encodée puis décodée | 1 |
| `losses.consistency` | Le latent prédit et celui de la vraie image suivante | 0 |

- **Reconstruction.** Elle ne compte que si l'AE apprend avec la dynamique. Un AE appris seul n'a que cette loss. Sur le carré en 10 × 10, la retirer a donné des simulations parfaites sur trois graines, mais l'AE ne sait alors plus encoder puis décoder une image.
- **Cohérence.** Elle rapproche le latent prédit de ceux que produit l'encodeur, une idée inspirée d'[Embed to Control](https://arxiv.org/abs/1506.07365). La cible est encodée sans bruit ni dropout. Le gradient passe des deux côtés : avec une cible détachée, tous les latents dérivaient ensemble et le modèle n'apprenait plus. Commencer avec un `lambda` faible, comme 0,01 : à 0,1 ou 1, le carré en 10 × 10 apprend bien plus lentement. Elle fonctionne aussi avec un AE figé. Elle ajoute un passage dans l'encodeur par batch.
- **Échelle de la cohérence.** `mse_normalisee_commune` (par défaut) divise l'écart par la variance moyenne des coordonnées dans le batch, et `mse_normalisee` par celle de chaque coordonnée. Sinon, rétrécir les latents suffirait à réduire la loss. On peut aussi donner le chemin d'une fonction `(predit, cible)` placée dans `utils/custom/`. Elle renvoie un écart par valeur, sans faire la moyenne, pour que chaque pas puisse être pesé.

`metriques.csv` contient chaque loss avant son `lambda`. `train_loss` reste la prédiction seule. Les anciens fichiers avec `entrainement.loss` fonctionnent toujours.

### Apprendre à enchaîner des pas dans le latent

`entrainement.pas_latents` reprend la règle du [schéma de la simulation](#repasser-par-une-image-ou-rester-dans-le-latent). Avec 4, chaque exemple contient un départ, 5 commandes et les 5 images suivantes. La dynamique part du vrai latent, puis de ses propres prédictions.

| Valeur | Ce qui est appris |
|---:|---|
| 0 (par défaut) | Une seule prédiction par départ |
| L > 0 | L + 1 prédictions enchaînées. Un départ trop proche de la fin de sa partie est écarté |
| -1 | La partie entière, avec `dynamique.batch_size = -1`. Sinon, le lancement est refusé |

- **Losses.** La prédiction et la cohérence sont des moyennes sur tous les pas. `poids_pas` leur donne plus ou moins d'importance : `"uniforme"` par défaut, ou le chemin d'une fonction qui renvoie un poids par pas, comme `utils.custom.poids_pas.croissant` (1, 2, 3, etc.) ou `decroissant`. On divise par la somme des poids, donc `range(1, 6)` et `range(10, 60, 10)` sont équivalents. La reconstruction porte sur les images de départ. Avec L = -1, elle porte sur toutes celles de la partie.
- **Gradient.** Il traverse tous les pas : le premier apprend aussi à ne pas gêner les suivants.
- **Bruit.** `bruit_latent` s'ajoute à chaque pas. Le baisser si l'apprentissage marche mal.
- **Images anciennes.** En conjoint avec plusieurs images d'historique, `losses.prediction.fenetre = true` note toutes les images redonnées par chaque latent prédit. Le modèle apprend ainsi à redonner aussi les anciennes, ce que demande `simulation.fenetre_decodee`.
- **Évaluation.** `val_bce` reste mesurée sur un seul pas, pour comparer les modèles entre eux. Pour choisir l'époque sur une simulation, régler `metrique_early_stopping` et `simulation.pas_latents`. Les deux `pas_latents` sont affichés au lancement et peuvent différer.

`dynamique.batch_size = -1` met tous les départs d'une partie dans un batch, quel que soit L. Il exige `episodes_melanges = 1`.

L = -1 est lent : une mise à jour par partie et des centaines de pas calculés l'un après l'autre. Sur le carré en 10 × 10, `entrainement.device = "cpu"` était 5 fois plus rapide que la carte graphique.

### Régler l'optimiseur

Dans `[autoencodeur]` et `[dynamique]` :

```toml
optimizer = "adamw"
optimizer_params = { weight_decay = 0.01 }
learning_rate = 0.001
lr_scheduler = "torch.optim.lr_scheduler.CosineAnnealingLR"
lr_scheduler_params = { T_max = 60 }
```

`optimizer` accepte aussi le chemin d'une classe, comme `torch.optim.RMSprop`. Les deux tables sont transmises à PyTorch. Un paramètre inconnu est refusé avant l'entraînement.

`weight_decay` ramène les poids vers 0. Il ne change pas le learning rate, qui dépend du scheduler. Celui-ci avance d'un cran à la fin de chaque époque. Avec `CosineAnnealingLR`, le learning rate part de sa valeur initiale et s'approche de 0 à la dernière époque si `T_max` vaut `epochs`. Il remonterait ensuite. La valeur utilisée à chaque époque est dans `metriques.csv`.

La patience ne change pas : l'entraînement peut s'arrêter avant la fin de la descente. Quand l'AE apprend avec la dynamique, l'optimiseur et le scheduler sont ceux de `[dynamique]`. L'encodeur et le décodeur gardent leur learning rate, réduit par leur gel. Garder un minimum de 0 (`eta_min`, valeur par défaut) pour que les deux baissent dans les mêmes proportions.

Pour une autre courbe, écrire dans `utils/custom/` une fonction qui reçoit l'optimiseur, par exemple une baisse en 1/n, et donner son chemin à `lr_scheduler` :

```python
from torch.optim.lr_scheduler import LambdaLR

def inverse(optimizer):
    """Diviser le learning rate initial par le numéro de l'époque."""
    return LambdaLR(optimizer, lambda n: 1 / (n + 1))
```

### Ajouter du bruit sur le latent

En simulation, une petite erreur sur le latent prédit peut suffire à changer l'image décodée. `entrainement.bruit_latent` entraîne les réseaux à supporter ces erreurs. Il fixe l'epsilon d'un bruit normal : `z + epsilon × std × N(0, 1)`, avec un nouveau tirage à chaque passage. 0 (par défaut) ne change rien.

| Phase | Où le bruit est ajouté |
|---|---|
| AE seul | Entre l'encodeur et le décodeur |
| Dynamique, quel que soit le gel | Sur les latents qu'elle reçoit, puis sur celui qu'elle prédit, avant le décodeur |

Le mode du world model décide : `train()` active le bruit, même si l'AE est figé, et `eval()` le coupe. Il n'y en a donc aucun en validation, en test ou en simulation. `train_loss` est mesurée avec le bruit et peut donc dépasser la loss de validation.

**Un bruit à l'échelle des latents.** `std` est l'écart-type des latents encodés, mesuré sur le batch (et sur les images de l'historique en encodage séparé). Le même sert avant et après la dynamique. Avec un bruit fixe, l'AE pourrait agrandir ses latents jusqu'à le rendre négligeable. Ici, des latents 10 fois plus grands reçoivent un bruit 10 fois plus grand, et le gradient en tient compte.

Pour choisir epsilon, comparer le bruit à la distance entre deux états voisins. Sur une grille régulière de 20 × 20 positions, elle vaut 0,17 écart-type. La frontière est donc à 0,087. Sur le carré, 0,02 a donné le meilleur résultat et 0,1 empêche d'apprendre.

**Éviter `tanh` comme borne du latent.** Sur le carré de 1 pixel, `tanh` a échoué avec ou sans bruit : en moins de 50 batchs, toutes les images donnaient le même latent, collé à une borne. Garder `identity`.

Le bruit a son propre générateur, initialisé par `entrainement.graine`. L'activer ne change donc ni les poids initiaux ni l'ordre des exemples.

**Une échelle commune ou une par coordonnée.** Avec `echelle_bruit = "commune"` (par défaut), `std` est la racine de la variance moyenne des coordonnées : le bruit est le même dans toutes les directions, et tourner les latents ne change rien. Avec `"coordonnee"`, chaque axe garde son écart-type. Le modèle peut alors étirer un axe librement, mais les axes jouent un rôle particulier. Préférer ce choix si une coordonnée varie naturellement bien moins que les autres : une échelle commune la noierait dans le bruit. Pour des écarts-types de 3 et 1, l'échelle commune vaut 2,24. La cohérence offre le même choix, voir [Équilibrer les losses](#équilibrer-les-losses). Les réglages testés dans `environments/` gardent l'échelle par coordonnée avec laquelle ils ont été mesurés.

**Juger le résultat sur une simulation longue.** Le bruit peut dégrader la prédiction à un pas tout en améliorant la suite. Or `val_bce` et le choix des meilleurs poids ne regardent qu'un pas.

Des bruits gaussiens proches sont utilisés dans ces articles.

- [Beyond Compression](https://arxiv.org/abs/2609.30198) (2026), le plus proche pour l'AE : bruit d'écart-type fixe juste après l'encodeur, pour écarter les latents et laisser une marge d'erreur à la dynamique. Un second bruit est ajouté à l'entrée de la dynamique. Sur leur simulation physique, chacun réduit l'erreur à 15 pas, mais le second augmente celle à un pas.
- [Embed to Control](https://arxiv.org/abs/1506.07365) (2015) : modèle variationnel qui tire au hasard les latents aux deux mêmes endroits, avant la dynamique et avant de décoder sa prédiction. Leur variance est apprise, alors qu'elle suit ici l'étalement du batch.
- [GameNGen](https://arxiv.org/abs/2408.14837) (2024) : bruit sur les images passées encodées d'un DOOM simulé. Son niveau varie et il est indiqué au modèle, ce qui n'est pas le cas ici. Sans ce bruit, la qualité chute après 10 à 20 images.
- [FeelWorld](https://arxiv.org/abs/2607.24267) (2026) : bruit sur les latents prédits puis réutilisés pour prédire la suite, en robotique. Son effet n'est pas mesuré séparément.

### Lire les résultats

Chaque lancement archive le TOML, le commit et les paramètres effectifs dans le dossier indiqué au démarrage. `metriques.csv` contient une ligne par époque. L'époque 0 décrit les poids initiaux, sans loss d'entraînement. Les autres lignes donnent la loss pendant les mises à jour, les trois erreurs de validation et la durée en secondes, validation comprise. Les moyennes portent sur toutes les valeurs des images, canaux compris, même si le dernier batch est incomplet.

Les valeurs faibles sont préférables pour la BCE, la MSE et la MAE (erreur absolue moyenne). Pour l'AE, `references_validation.json` donne les scores d'un écran noir et d'une copie exacte sur les mêmes historiques. Pour la dynamique, il donne ceux de la copie de la dernière image (`copie`) et de la reconstruction par l'AE de la vraie image suivante (`autoencodeur`), qui montre l'erreur due à l'AE seul. Avec `--test-final`, `test.json` contient ces comparaisons sur le test. La BCE utilise la convention de PyTorch aux bornes, avec un logarithme limité à −100. Pour un pixel blanc prédit noir, la contribution est donc 100. Une copie exacte d'un pixel à 0,5 donne une BCE de 0,693 environ.

Pour entraîner avec `binary_cross_entropy`, fournir des sorties dans [0, 1] à `BCELoss`. Avec `mse`, si une sortie sort de cet intervalle, la BCE d'évaluation est indisponible (case vide du CSV, `null` en JSON). Les autres mesures conservent les valeurs prédites.

## Examiner les reconstructions

Après avoir entraîné un AE, ouvrir la visionneuse avec le même TOML. La commande sans option utilise la partition **test**. Pour choisir une architecture ou ajuster l’entraînement, utiliser la validation.

```powershell
uv run python -m scripts.visualiser_ae
uv run python -m scripts.visualiser_ae --split validation --episode 1 --fps 10
```

La visionneuse charge les poids même si `mode = "creation"`. Elle utilise le nom configuré ou, pour `_defaut`, les poids les plus récemment modifiés du jeu. Après une collision de noms, sélectionner le dossier suffixé dans la liste ou passer son nom exact avec `--modele pong_ae-1`. Utiliser `--config chemin.toml` pour ouvrir une autre configuration. Le dataset choisi doit être compatible avec le modèle.

La fenêtre démarre en pause. L’original est à gauche, la reconstruction à droite. Les deux séries de miniatures vont de la plus ancienne image à **t**, agrandie par défaut. Cliquer sur une miniature de l’une ou l’autre série pour agrandir les deux images correspondantes. La sélection suit la lecture. La molette fait défiler les historiques longs. Chaque fenêtre conserve ses propres sorties, y compris si une image apparaît dans plusieurs fenêtres. La cible future ne fait pas partie de cette comparaison.

| Contrôle | Effet |
|---|---|
| Menus en haut | Changer de modèle ou de partition (`test`, `validation`, `entrainement`) |
| TOML… | Ouvrir une configuration avec Tk en conservant la partition et la cadence |
| Espace, flèches gauche et droite | Lecture ou pause, pas précédent ou suivant |
| Barre de progression | Cliquer ou glisser pour se placer en pause |
| Flèches haut et bas, numéro d’épisode | Épisode précédent ou suivant, saisie directe à partir de 1 dans la partition |
| Champ FPS, boutons − et + | Saisir une cadence ou l’ajuster par pas de 1 |
| Entrée, Échap | Valider ou annuler une saisie. Échap ferme la fenêtre hors saisie et menu |
| E | Alterner entre sortie brute, erreurs en rouge clair et carte seule |
| A | Amplifier les erreurs visibles par 1, 5 ou 10 |
| B | Pour un jeu binaire hors mode carte, sortie en noir et blanc (seuil à 0,5, par défaut) ou en niveaux de gris bruts |

La lecture enchaîne les épisodes et s’arrête à la fin de la partition. Seul l’épisode courant est reconstruit par lots, puis conservé en mémoire sur CPU. Un changement d’épisode peut donc prendre un instant. La cadence est une consigne de lecture.

L’intensité du rouge suit la moyenne des erreurs absolues sur les canaux du pixel. Les mesures de l’image sélectionnée et de tout l’historique utilisent les valeurs brutes, indépendamment du gain et du seuil. La BCE affiche `N/D` si la reconstruction sort de [0, 1].

## Interface des jeux

Chaque jeu implémente [EnvironnementBase](environments/base.py) et indique sa résolution, son nombre de canaux, ses valeurs minimale et maximale par canal et la longueur d'historique qu'il recommande. La valeur de `dataset.longueur_historique` reste celle utilisée par le modèle.

- `reinitialiser(graine=42)` démarre un match. Le jeu peut appeler `_historique_initial()` pour répéter son image initiale sans jouer de transition. Avec deux images de 64 × 48 à un canal, le tenseur a la forme `(2, 1, 48, 64)`.
- `avancer(touches)` avance d'une image et renvoie la nouvelle image et un booléen de fin de match. Une liste vide signifie qu'aucune touche n'est pressée.
- `rendre()` produit un tenseur PyTorch `uint8` de forme `(canaux, hauteur, largeur)`. Le score fait partie de l'image lorsqu'il est affiché.
- `encoder_entrees(touches)` traduit les touches pour le modèle. Chaque environnement choisit sa représentation.

## Conserver les paramètres d'une expérience

Au début d'une expérience, le script peut appeler cette fonction une seule fois.

```python
from utils.experience import demarrer_experience

config, dossier_resultats = demarrer_experience()
```

Le script utilise ensuite `config` pour ses calculs et écrit ses résultats dans `dossier_resultats`. Chaque lancement crée un dossier distinct sous `experience.dossier_resultats`, relatif au fichier TOML. Il contient une copie exacte de la configuration et un fichier `metadonnees.json` avec la date UTC, la graine et le commit Git (`null` si indisponible). Les modifications locales non commitées ne sont pas archivées. Chaque script reste responsable d'appliquer la graine à ses générateurs aléatoires.

## Organisation du projet

| Chemin | Rôle |
|---|---|
| `pipeline.toml` | Paramètres des expériences, regroupés par étape |
| `pyproject.toml` | Dépendances et outils de développement |
| `scripts/` | Le lanceur `jouer.py` lit `experience.jeu` et délègue à l'environnement choisi. `relire.py` relit un match avec ou sans images archivées. `collecter.py` génère des épisodes hors écran. `simuler.py` permet de jouer dans les prédictions d'un modèle. |
| [environments/](environments/README.md) | Interface commune et fonctionnement du [jeu de raquettes](environments/pong/README.md), du [pendule](environments/pendule/README.md) et du [carré](environments/carre/README.md). Chaque jeu testé garde ses réglages dans son `pipeline.toml`. |
| [models/](models/README.md) | Autoencodeur, dynamique, boucles d'entraînement et world model |
| `utils/` | Configuration, données, visionneuse, simulation autonome et base des modèles à mémoire. [utils/custom/](utils/custom/README.md) réunit les fonctions et architectures choisies par leur chemin. |
| `data/` | Enregistrements et partitions |
| `results/` | Poids, configuration utilisée, mesures et rendus par expérience |
| [tests/](tests/README.md) | Lancement des tests, découverte des jeux et configurations de référence. |

Le [plan de travail](ISSUES.md) est découpé en tâches à cocher. Chaque PR cible `main`, référence son issue et met à jour la documentation si nécessaire.
