"""Réseau dense configurable, partagé par la dynamique et les décodeurs."""

from torch import nn

from .activations import couches_dropout, creer_activation, lire_dropout


def reseau_dense(entree: int, sortie: int, config: dict, contexte: str,
                 activation_sortie: str = "identity") -> nn.Sequential:
    """Enchaîner les couches cachées d'une section du TOML puis une projection.

    `activation_sortie` sert si la section n'en choisit pas. `contexte` est le nom de
    la section, cité dans les erreurs.
    """
    if not isinstance(config, dict):
        raise ValueError(f"Section {contexte} attendue")
    dimensions = config.get("dimensions_cachees")
    activations = config.get("activation")
    if not isinstance(dimensions, list) or not isinstance(activations, list):
        raise ValueError("dimensions_cachees et activation doivent être des listes")
    if len(dimensions) != len(activations):
        raise ValueError(f"{contexte} attend deux listes de même longueur")

    dropout = lire_dropout(config, len(dimensions), contexte)
    couches = []
    for i, (taille, nom, p) in enumerate(zip(dimensions, activations, dropout), 1):
        couche = f"{contexte}, couche {i}"
        if type(taille) is not int or taille < 1:
            raise ValueError(f"{couche} : entier positif attendu")
        couches.extend([nn.Linear(entree, taille), creer_activation(nom, couche)])
        couches.extend(couches_dropout(p, nn.Dropout))
        entree = taille
    couches.append(nn.Linear(entree, sortie))
    couches.append(creer_activation(
        config.get("activation_sortie", activation_sortie),
        f"{contexte}.activation_sortie",
    ))
    return nn.Sequential(*couches)
