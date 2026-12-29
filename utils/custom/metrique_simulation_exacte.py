"""Juger un world model sur des parties entières, rejouées dans ses prédictions."""

import torch

from utils.dataset import encoder_commandes
from utils.simulation import arrondir_pixels


def simulation_exacte(modele, dataset, reglages: dict) -> float:
    """Renvoyer la part d'images entièrement justes, entre 0 et 1.

    Chaque partie part de sa première image et reprend ses touches. Le modèle ne
    revoit ensuite que ses propres images, comme en simulation. Un seul pixel faux
    rend l'image fausse. `pas_simulation` (200 par défaut) limite chaque partie.
    """
    limite = reglages.get("pas_simulation", 200)
    device = next(modele.parameters()).device
    parties = []
    for episode in range(len(dataset.episodes)):
        images, touches = dataset.lire_episode(episode)
        commandes = encoder_commandes(touches[:limite], dataset.vocabulaire)
        parties.append((torch.tensor(images[:limite + 1]), torch.tensor(commandes)))
    # Les plus longues d'abord : à chaque pas, les parties en cours sont les premières.
    parties.sort(key=lambda partie: len(partie[1]), reverse=True)
    longueurs = [len(commandes) for _, commandes in parties]
    images, commandes = (
        torch.nn.utils.rnn.pad_sequence(tenseurs).to(device)
        for tenseurs in zip(*parties)
    )

    etendue = dataset.pixel_max - dataset.pixel_min
    # Même amorce que la simulation : l'image de départ remplit l'historique.
    historique = images[0].unsqueeze(1).repeat_interleave(
        dataset.longueur_historique, dim=1
    )
    justes = torch.zeros((), dtype=torch.long, device=device)
    for pas in range(longueurs[0]):
        en_cours = sum(longueur > pas for longueur in longueurs)
        historique = historique[:en_cours]
        normalise = (historique.float() - dataset.pixel_min) / etendue
        sortie = modele(normalise, commandes[pas, :en_cours].float())
        prediction = arrondir_pixels(sortie, dataset.pixel_min, dataset.pixel_max)
        reelle = images[pas + 1, :en_cours]
        justes += (prediction == reelle).flatten(1).all(1).sum()
        historique = torch.cat((historique[:, 1:], prediction[:, None]), dim=1)
    return justes.item() / sum(longueurs)
