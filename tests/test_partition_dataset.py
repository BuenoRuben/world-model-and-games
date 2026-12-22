"""Contrôler la répartition des épisodes indépendamment du jeu."""

import pytest

from utils.dataset import repartir_episodes


FRACTIONS = {
    "fraction_entrainement": 0.8, "fraction_validation": 0.1, "fraction_test": 0.1
}


def _episodes(nombre):
    """Créer des références distinctes, de longueurs volontairement différentes."""
    return [
        {"fichier": f"{i:06d}.npz", "graine": i, "transitions": 10 + i}
        for i in range(nombre)
    ]


@pytest.mark.parametrize("nombre, attendu", [
    (10, [8, 1, 1]),
    (7, [5, 1, 1]),
], ids=["exact", "arrondi"])
def test_tailles_partitions(nombre, attendu):
    """Respecter les proportions et affecter chaque épisode complet une fois."""
    lignes = _episodes(nombre)
    partitions = repartir_episodes(lignes, FRACTIONS, 42)
    nombres = [len(partitions[nom]) for nom in ("entrainement", "validation", "test")]
    assert nombres == attendu
    affectes = [ligne for partie in partitions.values() for ligne in partie]
    assert sorted(affectes, key=lambda ligne: ligne["graine"]) == lignes


@pytest.mark.parametrize("nombre", [1, 2])
def test_petite_collecte(nombre):
    """Conserver les très petites collectes pour l'entraînement seul."""
    lignes = _episodes(nombre)
    partitions = repartir_episodes(lignes, FRACTIONS, 42)
    assert sorted(
        partitions["entrainement"], key=lambda ligne: ligne["graine"]
    ) == lignes
    assert partitions["validation"] == []
    assert partitions["test"] == []


def test_fichier_duplique():
    """Un fichier référencé deux fois ne doit pas compter comme deux épisodes."""
    lignes = _episodes(3)
    with pytest.raises(ValueError, match="fichiers d'épisode dupliqués"):
        repartir_episodes(lignes + [lignes[0].copy()], FRACTIONS, 42)


def test_graine_episode_repetee():
    """Garder deux matchs distincts ayant la même graine dans une partition."""
    lignes = _episodes(4)
    lignes[1]["graine"] = lignes[0]["graine"]
    fractions = {"fraction_entrainement": 0.5, "fraction_validation": 0.25,
                 "fraction_test": 0.25}
    partitions = repartir_episodes(lignes, fractions, 42)
    # Le mélange des trois groupes donne le singleton 2, le groupe 0 et 1,
    # puis le singleton 3. La coupure souhaitée après 2 épisodes tomberait
    # au milieu du groupe. Les frontières voisines 1 et 3 sont à égalité.
    assert partitions == {
        "entrainement": [lignes[2]],
        "validation": [lignes[0], lignes[1]],
        "test": [lignes[3]],
    }
