"""Conserver les pressions simultanées de Pong dans le dataset."""

import json
from pathlib import Path

from environnements.pong.jeu import Pong
from scripts.preparer_dataset import preparer_dataset
from utils.config import charger_config
from utils.dataset import DatasetEpisodes
from utils.enregistrement import Enregistreur


def test_touches_opposees_et_inconnues(tmp_path):
    """Z et S annulent leur mouvement, mais restent actifs avec la touche X."""
    reference = Path(__file__).with_name("config.toml")
    reglages = reference.read_text(encoding="utf-8").replace(
        "[experience]\ngraine = 42",
        '[experience]\njeu = "pong"\ngraine = 17\n'
        'dossier_donnees = "donnees"\ndossier_resultats = "resultats"',
    ).replace("max_pas_episode = 3000", "max_pas_episode = 1")
    reglages += (
        "\n[dataset]\nfraction_entrainement = 0.8\n"
        "fraction_validation = 0.1\nfraction_test = 0.1\n"
    )
    chemin = tmp_path / "pipeline.toml"
    chemin.write_text(reglages, encoding="utf-8")
    config = charger_config(chemin)
    jeu = Pong(config)
    enregistreur = Enregistreur(config, jeu.rendre().numpy())
    initiale = jeu.raquettes.copy()
    touches = ["z", "s", "x"]
    image, termine = jeu.avancer(touches)
    assert termine
    assert jeu.raquettes == initiale
    enregistreur.ajouter(touches, image.numpy())
    collecte = tmp_path / "collecte"
    nom_fichier = "000001.npz"
    enregistreur.sauvegarder(collecte / nom_fichier)
    manifeste = {"jeu": "pong", "episodes": [
        {"fichier": nom_fichier, "graine": 17, "transitions": 1,
         "comptes_touches": {"z": 1, "s": 1, "x": 1}},
    ]}
    (collecte / "manifeste.json").write_text(json.dumps(manifeste), encoding="utf-8")
    dossier = preparer_dataset(collecte, "dataset", chemin)
    dataset = DatasetEpisodes(dossier, "entrainement")
    _, commande, _ = dataset[0]
    actives = {
        touche for touche, valeur in zip(dataset.vocabulaire, commande) if valeur
    }
    assert actives == {"z", "s", "x"}
