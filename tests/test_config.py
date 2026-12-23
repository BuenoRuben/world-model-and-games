"""Vérifier la configuration indépendamment du moteur de jeu."""

import tomllib

import pytest

from utils.config import CONFIG_DEFAUT, charger_config, dossier_entrainement


@pytest.mark.parametrize("section, cle, valeur", [
    ("autoencodeur", "batch_size", 0),
    ("autoencodeur", "epochs", -1),
    ("autoencodeur", "learning_rate", 0),
    ("autoencodeur", "learning_rate", float("nan")),
    ("autoencodeur", "optimizer", "inconnu"),
    ("autoencodeur", "loss", "inconnue"),
    ("entrainement", "device", "inconnu"),
    ("entrainement", "graine", -1),
])
def test_reglage_entrainement_invalide(config_ae, chemin_config, section, cle, valeur):
    """Signaler précisément le réglage invalide avant d'accéder au dataset."""
    config_ae[section][cle] = valeur
    with pytest.raises(ValueError, match=cle):
        dossier_entrainement(config_ae, chemin_config)


def test_dataset_existant(config_ae, chemin_config, tmp_path):
    """Retrouver uniquement le dossier créé pour ce test dans sa racine temporaire."""
    attendu = tmp_path / "data/demo/datasets/mon_dataset"
    assert not attendu.exists()
    attendu.mkdir(parents=True)
    assert dossier_entrainement(config_ae, chemin_config) == attendu


def test_dataset_absent(config_ae, chemin_config, tmp_path):
    """La sélection d'un dataset absent doit échouer sans créer son dossier."""
    absent = tmp_path / "data/demo/datasets/mon_dataset"
    assert not absent.exists()
    with pytest.raises(FileNotFoundError) as erreur:
        dossier_entrainement(config_ae, chemin_config)
    assert str(absent) in str(erreur.value)
    assert not absent.exists()


def test_config_defaut_depuis_autre_dossier(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with CONFIG_DEFAUT.open("rb") as fichier:
        assert charger_config() == tomllib.load(fichier)


def test_jeu_sans_parametres(chemin_config):
    config = charger_config(chemin_config)
    assert config["experience"]["jeu"] == "demo"
    assert config["dynamique"]["longueur_historique"] == 4
    assert "jeux" not in config


def test_parametres_sans_environnement(chemin_config):
    contenu = chemin_config.read_text().replace('"demo"', '"unknown"')
    chemin_config.write_text(contenu + "[jeux.unknown]\n")
    with pytest.raises(ValueError, match="Jeu inconnu : unknown"):
        charger_config(chemin_config)


@pytest.mark.parametrize("valeur", ["0", "-1", "true", "2.5"])
def test_historique_invalide(chemin_config, valeur):
    contenu = chemin_config.read_text().replace(
        "longueur_historique = 4", f"longueur_historique = {valeur}"
    )
    chemin_config.write_text(contenu)
    with pytest.raises(ValueError, match="longueur_historique"):
        charger_config(chemin_config)


@pytest.mark.parametrize(
    "entrainement, validation, message",
    [(0.7, 0.1, "somme"), (-0.1, 1.0, "comprise entre")],
)
def test_fractions_invalides(chemin_config, entrainement, validation, message):
    contenu = chemin_config.read_text().replace("0.8", str(entrainement))
    contenu = contenu.replace(
        "fraction_validation = 0.1", f"fraction_validation = {validation}"
    )
    chemin_config.write_text(contenu)
    with pytest.raises(ValueError, match=message):
        charger_config(chemin_config)


@pytest.mark.parametrize("valeur", ["0", "-1", "2.5", "true"])
def test_nombre_episodes_invalide(chemin_config, valeur):
    """Refuser les quantités non positives ou non entières avant toute collecte."""
    with chemin_config.open("a", encoding="utf-8") as fichier:
        fichier.write(f"[collecte]\nepisodes = {valeur}\n")
    with pytest.raises(ValueError, match="collecte[.]episodes"):
        charger_config(chemin_config)


def test_ancien_historique_vers_dataset(chemin_config):
    """Lire les TOML qui ne déclarent la longueur que dans la dynamique."""
    assert charger_config(chemin_config)["dataset"]["longueur_historique"] == 4


def test_historique_dataset_prioritaire(chemin_config):
    """Préférer la nouvelle clé si la dynamique indique encore quatre images."""
    texte = chemin_config.read_text(encoding="utf-8")
    chemin_config.write_text(
        texte.replace("[dataset]", "[dataset]\nlongueur_historique = 2"),
        encoding="utf-8",
    )
    assert charger_config(chemin_config)["dataset"]["longueur_historique"] == 2
