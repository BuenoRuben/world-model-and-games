# Autoencodeur et dynamique

![Deux images de Pong sont encodées ensemble dans un vecteur de 64 valeurs puis reconstruites dans leur ordre initial.](../Schemas/autoencodeur.svg)

## Un vecteur par image ou par historique ?

Prenons deux images monochromes de 48 × 64 pixels par historique. Avec la dimension latente de 256 de [pipeline.toml](../pipeline.toml), le mode conjoint produit un seul vecteur de 256 valeurs pour la paire. En mode séparé, les deux images passent par le même réseau et donnent chacune un vecteur de 256 valeurs. Le schéma utilise 64 valeurs.

| Dimension | Séparé | Conjoint |
|---|---:|---:|
| Canaux d'entrée par encodage | 1 | 2 |
| Canaux intermédiaires | 32, 64, 128 | 32, 64, 128 |
| Latents par historique | 2 × 256 | 1 × 256 |
| Canaux de sortie par décodage | 1 | 2 |

`autoencodeur.dimension_latente` fixe la taille d'un vecteur. Pour consacrer 256 valeurs à la paire dans les deux modes, choisir 128 en séparé et 256 en conjoint. Ce réglage reste manuel.

## Choisir les activations

Chaque couche accepte `identity` et les
[activations de PyTorch](https://docs.pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity),
sauf `GLU`, qui change les dimensions, et `MultiheadAttention`, qui attend plusieurs
entrées. Les majuscules et les `_` ne comptent pas : `leaky_relu` et `LeakyReLU` sont
équivalents.

Les paramètres s'ajoutent après des `:`, dans l'ordre de PyTorch ou par leur nom. Sans
paramètre, PyTorch utilise ses valeurs par défaut.

| TOML | PyTorch |
|---|---|
| `"relu"` | `nn.ReLU()` |
| `"leaky_relu:0.2"` | `nn.LeakyReLU(0.2)` |
| `"hardtanh:-2:2"` | `nn.Hardtanh(-2, 2)` |
| `"softplus:threshold=10"` | `nn.Softplus(threshold=10)` |
| `"block_softshrink:0.1"` | Absente de PyTorch, [définie ici](activations.py) |

La projection finale de l'encodeur produit toujours `dimension_latente` valeurs.
Garder `activation_linear = "identity"` pour laisser ces valeurs libres.
Si une coordonnée vaut −2, une ReLU en sortie de la dynamique empêcherait de
la prédire. Une sigmoïde limiterait toutes les coordonnées à l'intervalle de 0 à 1.
La sigmoïde du décodeur sert, elle, à produire des pixels normalisés pour la BCE.

## Configurer la dynamique

Dans `[dynamique.mlp]`, chaque valeur de `dimensions_cachees` a son entrée dans
`activation`. Des listes vides gardent uniquement la projection finale et son
`activation_sortie` (par défaut `identity`). Avec 133 touches, deux images et
256 coordonnées, le MLP reçoit 389 valeurs en conjoint ou 645 en séparé.
Les touches suivent l'ordre de `dataset.vocabulaire`, y compris au repos où
elles valent toutes zéro. La sortie contient toujours 256 valeurs dans cet exemple.

### Prédire le changement du latent

Avec `predict_delta = true` dans `[dynamique]`, le réseau prédit un changement, ajouté
au latent courant. Pour ne pas bouger, il lui suffit de prédire 0, au lieu de recopier
exactement son entrée. Avec `activation_sortie = "softshrink:0.1"`, un changement entre
−0,1 et 0,1 devient exactement 0, ce qui évite une lente dérive au repos. Un seuil trop
grand empêche d'apprendre : le changement reste à 0, où le gradient est nul.

Softshrink agit sur chaque coordonnée séparément. Son effet dépend donc de l'orientation
des positions dans le latent. `block_softshrink`, le seuillage doux par bloc, regarde la
longueur du changement et garde sa direction : `max(0, 1 - λ / ||Δz||) Δz`. Avec λ = 0,1 :

| Changement | `softshrink:0.1` | `block_softshrink:0.1` |
|---|---|---|
| (1 ; 0) | (0,9 ; 0) | (0,9 ; 0) |
| (0,71 ; 0,71), même longueur | (0,61 ; 0,61), longueur 0,86 | (0,64 ; 0,64), longueur 0,9 |
| (1 ; 0,08) | (0,9 ; 0), direction changée | (0,9 ; 0,07) |

L'idée est proche de GateL0RD
([Gumbsch, Butz et Martius, 2021](https://arxiv.org/abs/2110.15949)), un réseau récurrent
dont le latent reste constant sauf quand il doit changer. Il y parvient autrement : une
porte apprise, qui peut valoir exactement 0, multiplie le changement de chaque coordonnée,
et une pénalité L0 limite le nombre de changements. Ici, il n'y a ni porte ni pénalité,
seulement un seuil fixe.

Le latent courant est celui de la fenêtre en conjoint, et celui de
la dernière image en séparé.

L'addition se trouve dans [Dynamique](dynamiques/base.py) et vaut pour toutes les
architectures : une nouvelle classe code seulement `_calculer`. Les losses portent sur le
latent obtenu après l'addition. Pendant l'entraînement, le changement s'ajoute au latent
bruité, donc le réseau apprend aussi à corriger `bruit_latent`.

## Ajouter du dropout

Pendant l'entraînement, le dropout met à zéro des sorties prises au hasard et
multiplie les autres par 1 / (1 - p). Le réseau ne peut alors pas dépendre d'un
seul neurone. Il est coupé en évaluation, en simulation et dans un réseau figé.

| Section | Une valeur par | Ce qui est coupé |
|---|---|---|
| `autoencodeur.encodeur.dropout` | convolution | des canaux entiers |
| `autoencodeur.decodeur.dropout` | convolution, la dernière à 0 | des canaux entiers |
| `dynamique.mlp.dropout` | couche cachée | des neurones |

Avec `dropout = [0, 0.5]`, la deuxième couche perd chaque sortie une fois sur
deux. Chaque valeur vérifie 0 ≤ p < 1. Une liste absente vaut 0 partout, comme
dans les modèles déjà sauvegardés. Le latent n'est jamais coupé : avec 2 valeurs,
en perdre une effacerait la moitié de la position.

Le dropout fait partie de l'architecture. Un AE chargé garde donc celui de son
propre `pipeline.toml`, utilisé seulement dans les parties dont le gel est inférieur
à 1. Une dynamique chargée garde aussi son `predict_delta`.

## Prédire une image avec WorldModel

Depuis la racine, avec le dataset préparé indiqué dans le TOML, cet exemple
initialise des poids aléatoires. Il vérifie les dimensions avant entraînement.

```python
from models.world_model import WorldModel
from utils.config import charger_config, dossier_entrainement
from utils.dataset import DatasetEpisodes

config = charger_config()
dataset = DatasetEpisodes(dossier_entrainement(config), "validation")
modele = WorldModel.depuis_config(config, dataset)
modele.fige = True
historique, commande, cible = dataset[0]
image = modele(historique.unsqueeze(0), commande.unsqueeze(0))
print(tuple(image.shape))  # (1, 1, 48, 64) pour Pong
```

Pour réutiliser deux réseaux existants, appeler `WorldModel(ae, dynamique)`.
Le constructeur conserve leur état. Pour entraîner uniquement la dynamique,
figer `modele.autoencodeur` avec sa propriété `fige`. Défiger le modèle entier
réactive les deux composants. La prédiction reste continue et différentiable.
En conjoint, seule la dernière image décodée est renvoyée. En séparé, la
dynamique prédit directement le vecteur d'une image.

## Suivre les dimensions

Un batch contient B historiques de T images, de la plus ancienne à la plus récente. Chaque image a C canaux, une hauteur H et une largeur W. D désigne la dimension latente.

| Étape | `separe` | `conjoint` (par défaut) |
|---|---|---|
| Entrée de l'AE | (B, T, C, H, W) | (B, T, C, H, W) |
| Première convolution | (B × T, C, H, W) | (B, T × C, H, W) |
| Sortie de `encoder` | (B, T, D) | (B, D) |
| Sortie de `decoder` | (B, T, C, H, W) | (B, T, C, H, W) |

Avec deux images RGB, le mode conjoint empile les canaux dans l'ordre R₁, G₁, B₁, R₂, G₂, B₂. Le dernier canal du décodeur réglé sur `"auto"` adapte la sortie à six canaux. Une valeur explicite incompatible déclenche une erreur dès la construction.

## Essayer les deux modes

Depuis la racine du dépôt, cet exemple utilise des poids aléatoires et deux historiques de Pong. Il vérifie les dimensions avant tout entraînement.

```python
import torch
from models.autoencoders import AutoencodeurConvolutif
from utils.config import charger_config

config = charger_config()["autoencodeur"]
images = torch.zeros(2, 2, 1, 48, 64)
for mode in ("separe", "conjoint"):
    ae = AutoencodeurConvolutif(
        (1, 48, 64), dict(config, encodage=mode), longueur_historique=2
    )
    z = ae.encoder(images)
    print(mode, tuple(z.shape), tuple(ae.decoder(z).shape))
```

Avec les réglages du dépôt, on obtient les formes suivantes.

```text
separe (2, 2, 256) (2, 2, 1, 48, 64)
conjoint (2, 256) (2, 2, 1, 48, 64)
```

## Recharger un modèle nommé

Après une création avec `nom = "pong_ae"`, utiliser le nom exact affiché par le lanceur, suffixe compris. Depuis la racine du dépôt avec le dossier de résultats par défaut, le chargement Python fonctionne sans la collecte ni le dataset.

```python
from models.autoencoders import charger_autoencodeur

ae = charger_autoencodeur(jeu="pong", nom="pong_ae", device="cpu")
```

Pour un autre dossier de résultats, passer `racine=Path("mes_resultats")` après import de `Path` depuis `pathlib`. Conserver ensemble `pipeline.toml` (architecture), `metadonnees.json` (dimensions, normalisation et époque retenue) et `poids.pt` (paramètres et buffers). Le chargement restitue le modèle pour utilisation directe. L’état de l’optimiseur n’est pas enregistré.

### Gel et dégel

`charger_autoencodeur` renvoie un modèle figé en mode évaluation. Pour entraîner une dynamique avec une erreur sur les pixels, utiliser `ae.decoder(z_predit)` en laissant PyTorch suivre les opérations. Le gradient remonte jusqu’à `z_predit` sans s’accumuler sur les poids de l’AE.

| Action | Mode juste après l’action | Gradients des paramètres |
|---|---|---|
| `ae.fige = True` | Évaluation | Désactivés, anciens gradients effacés |
| `ae.fige = False` | Entraînement | Réactivés pour toutes les couches |
| `ae.eval()` | Évaluation | Inchangés |
| `ae.train()` | Entraînement | Inchangés |

`ae.figer_parties(encodeur=False, decodeur=True)` fige une seule des deux parties, qui
passe aussi en évaluation. Une nouvelle architecture d'AE doit donc ranger ses couches
dans `encodeur` et `decodeur`.

La lecture de `ae.fige` indique si tous les paramètres sont gelés. Pour évaluer un modèle dégelé, appeler `ae.eval()` après le dégel. Un dégel ne restaure aucun état d’optimiseur.

## Entraîner sur un dataset

Choisir `autoencodeur.encodage` dans le TOML puis suivre les [instructions d'entraînement](../README.md#entraîner-et-évaluer-les-modèles). Le lanceur lit T dans le dataset préparé. Pour modifier T, changer `dataset.longueur_historique` puis préparer un nouveau dataset. Changer uniquement le mode d'encodage permet de réutiliser les mêmes données.

Les deux modes reconstruisent tout l'historique normalisé entre 0 et 1. La commande et l'image suivante restent réservées à la dynamique. La perte couvre tous les pixels de l'historique. Une faible erreur moyenne peut donc masquer la disparition d'une petite balle.

Le [contrat commun](autoencoders/base.py) enchaîne `encoder` et `decoder`. Le [modèle convolutif](autoencoders/convolutif.py) gère l'empilement et la restitution des images.

## Partager les boucles d'apprentissage

`Modele` ([base.py](base.py)) porte `entrainer()` et `evaluer()` : époques,
patience, choix des meilleurs poids et métriques. Un modèle décrit seulement
`_batchs` (les tenseurs qu'il lit) et `_comparaisons` (prédiction et cible).
`_perte` et `_groupes` permettent de changer la loss et les learning rates.
L'AE compare sa reconstruction à l'historique. `WorldModel` compare l'image
prédite à l'image suivante. `WorldModel.entrainer()` entraîne d'abord un nouvel AE seul
si besoin, puis ensemble les parties dont le
[`gel`](../README.md#choisir-ce-qui-apprend) est inférieur à 1.

## Modèles à mémoire

[ModeleSequence](../utils/sequence.py) hérite aussi de `Modele`, mais ne contient ni AE ni dynamique. Voir [Entraîner un modèle à mémoire](../README.md#entraîner-un-modèle-à-mémoire). Son décodeur et le MLP de la dynamique partagent [reseau_dense](denses.py).

## Recharger un world model

```python
from models.chargement import charger_world_model

# Modèle figé et métadonnées de la dynamique (touches, pixels, dataset)
modele, meta = charger_world_model(jeu="pong", nom="essai")
```

Le dossier `results/pong/world_models/essai/` ne contient que des références.
Il faut conserver les dossiers de l'AE et de la dynamique qu'il nomme.
