"""Juger un world model sur des parties entières, rejouées dans ses prédictions."""

import torch

from utils.dataset import encoder_commandes
from utils.simulation import Deroulement


def simulation_exacte(modele, dataset, reglages: dict) -> float:
    """Renvoyer la part d'images entièrement justes, entre 0 et 1.

    Chaque partie part de sa première image et reprend ses touches. Le modèle ne
    revoit ensuite que ses propres prédictions, comme en simulation. Un seul pixel
    faux rend l'image fausse. `pas_simulation` (200 par défaut) limite chaque partie
    `pas_latents` et `fenetre_decodee` se règlent comme pour la simulation.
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

    # Même amorce que la simulation : l'image de départ remplit l'historique.
    deroulement = Deroulement(
        modele,
        images[0].unsqueeze(1).repeat_interleave(dataset.longueur_historique, dim=1),
        dataset.pixel_min, dataset.pixel_max, reglages.get("pas_latents", 0),
        reglages.get("fenetre_decodee", False),
    )
    justes = torch.zeros((), dtype=torch.long, device=device)
    for pas in range(longueurs[0]):
        en_cours = sum(longueur > pas for longueur in longueurs)
        deroulement.garder(en_cours)
        prediction = deroulement.avancer(commandes[pas, :en_cours].float())
        reelle = images[pas + 1, :en_cours]
        justes += (prediction == reelle).flatten(1).all(1).sum()
    return justes.item() / sum(longueurs)
