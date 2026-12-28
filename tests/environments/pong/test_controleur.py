"""Contrôler les choix des deux raquettes avec des probabilités déterministes."""

from dataclasses import replace

import pytest

from environments.pong.controleur import Controleur, Parametres


@pytest.mark.parametrize("surcharges", [
    {"min_pas_maintien": 0},
    {"min_pas_maintien": 8, "max_pas_maintien": 3},
    {"probabilite_vers_balle": 1.1},
    {"probabilite_touche_supplementaire": -0.1},
], ids=["maintien_nul", "intervalle_inverse", "au_dessus_de_un", "sous_zero"])
def test_parametres_invalides(surcharges):
    """Refuser les réglages incohérents avant le premier tirage."""
    with pytest.raises(ValueError):
        Parametres(**surcharges)


def _controleur(**surcharges):
    """Neutraliser les touches supplémentaires sauf demande explicite du scénario."""
    reglages = {"probabilite_touche_supplementaire": 0} | surcharges
    return Controleur(graine=42, parametres=Parametres(**reglages))


@pytest.mark.parametrize("reglages, attendu", [
    ({"probabilite_vers_balle": 1}, ["up", "z"]),
    ({"probabilite_vers_balle": 0, "oppose_si_pas_vers_balle": 1}, ["down", "s"]),
    ({"probabilite_vers_balle": 0, "oppose_si_pas_vers_balle": 0,
      "deux_si_immobile": 0}, []),
    ({"probabilite_vers_balle": 0, "oppose_si_pas_vers_balle": 0,
      "deux_si_immobile": 1},
     ["down", "s", "up", "z"]),
    ({"probabilite_vers_balle": 0, "oppose_si_pas_vers_balle": 0, "deux_si_immobile": 0,
      "touches_supplementaires": ("x", "a", "space"),
      "probabilite_touche_supplementaire": 1},
     ["a", "space", "x"]),
], ids=["vers_balle", "oppose", "immobile", "opposees", "touches_supplementaires"])
def test_commande_balle_au_dessus_des_raquettes(jeu, reglages, attendu):
    """Distinguer les commandes, même quand les déplacements sont identiques."""
    jeu.balle.y = 10
    touches = _controleur(**reglages).choisir_commande(jeu)
    assert sorted(touches) == attendu


def test_raquettes_independantes(jeu):
    """Avec les centres à 15 et 35, viser la balle à 27 en sens opposés."""
    jeu.raquettes = [10, 30]
    jeu.balle.y = 26
    touches = _controleur(probabilite_vers_balle=1).choisir_commande(jeu)
    assert sorted(touches) == ["s", "up"]


def test_centres_alignes(jeu):
    """À égalité des centres, décider d'une direction pour chaque raquette."""
    jeu.raquettes = [22, 22]  # 22 + 10 / 2 = 27
    jeu.balle.y = 26  # 26 + 2 / 2 = 27
    touches = _controleur(probabilite_vers_balle=1).choisir_commande(jeu)
    assert len(touches) == 2
    assert len({"z", "s"}.intersection(touches)) == 1
    assert len({"up", "down"}.intersection(touches)) == 1


def test_maintien_trois_pas(jeu):
    """Garder la direction initiale trois pas puis réagir au quatrième."""
    controleur = _controleur(
        min_pas_maintien=3, max_pas_maintien=3, probabilite_vers_balle=1
    )
    jeu.balle.y = 10
    assert sorted(controleur.choisir_commande(jeu)) == ["up", "z"]
    jeu.balle.y = 40
    for _ in range(2):
        assert sorted(controleur.choisir_commande(jeu)) == ["up", "z"]
    assert sorted(controleur.choisir_commande(jeu)) == ["down", "s"]


@pytest.fixture
def rebonds_parfaits(jeu):
    """Jouer 1 000 pas parfaits et noter la hauteur de chaque impact."""
    jeu.regles = replace(jeu.regles, max_pas_episode=1000)
    controleur = _controleur(fraction_parties_parfaites=1)
    impacts = {-1: [], 1: []}
    termine = False
    while not termine:
        dx = jeu.balle.dx
        _, termine = jeu.avancer(controleur.choisir_commande(jeu))
        assert jeu.scores == [0, 0]
        if jeu.balle.dx != dx:
            cote = 0 if dx < 0 else 1
            impacts[dx].append(jeu.balle.y - jeu.raquettes[cote])
    assert jeu.pas == 1000
    return impacts


def test_joueur_parfait(rebonds_parfaits):
    """1. Ne jamais manquer la balle, des deux côtés, jusqu'à la limite de pas."""
    assert rebonds_parfaits[-1]
    assert rebonds_parfaits[1]


def test_impacts_varies(rebonds_parfaits):
    """2. Ne pas rejouer toujours le même échange."""
    assert len(set(rebonds_parfaits[-1])) > 2
    assert len(set(rebonds_parfaits[1])) > 2


def test_fraction_parties_parfaites():
    """3. Obtenir environ 50 joueurs parfaits sur 1 000 avec 5 %."""
    parametres = Parametres(fraction_parties_parfaites=0.05)
    parfaits = sum(Controleur(graine, parametres).parfait for graine in range(1000))
    assert 30 <= parfaits <= 70


def test_anciennes_collectes_reproductibles(jeu):
    """4. Garder les tirages antérieurs quand aucune partie n'est parfaite."""
    controleur = Controleur(7, Parametres(probabilite_touche_supplementaire=0))
    # Séquence produite par le contrôleur avant l'ajout des parties parfaites.
    attendu = ([["down", "s"]] * 7 + [["s", "up"]] * 10
               + [["down", "up", "z"]] * 4 + [["up", "z"]] * 10)
    for touches in attendu:
        assert controleur.choisir_commande(jeu) == touches
        jeu.avancer(touches)
