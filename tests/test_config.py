"""Vérifier la configuration indépendamment du moteur de jeu."""

import tomllib

import pytest

from utils.config import DEFAULT_CONFIG, load_config


def test_default_config_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with DEFAULT_CONFIG.open("rb") as file:
        assert load_config() == tomllib.load(file)


def test_custom_game_without_parameters(config_path):
    config = load_config(config_path)
    assert config["experiment"]["game"] == "demo"
    assert config["dynamics"]["history_length"] == 4
    assert "games" not in config


def test_parameters_without_environment(config_path):
    content = config_path.read_text().replace('"demo"', '"unknown"')
    config_path.write_text(content + "[games.unknown]\n")
    with pytest.raises(ValueError, match="Jeu inconnu : unknown"):
        load_config(config_path)


@pytest.mark.parametrize("value", ["0", "-1", "true", "2.5"])
def test_invalid_history(config_path, value):
    content = config_path.read_text().replace("length = 4", f"length = {value}")
    config_path.write_text(content)
    with pytest.raises(ValueError, match="history_length"):
        load_config(config_path)


@pytest.mark.parametrize(
    "train, validation, message",
    [(0.7, 0.1, "somme"), (-0.1, 1.0, "comprise entre")],
)
def test_invalid_fractions(config_path, train, validation, message):
    content = config_path.read_text().replace("0.8", str(train))
    content = content.replace(
        "validation_fraction = 0.1", f"validation_fraction = {validation}"
    )
    config_path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_config(config_path)


@pytest.mark.parametrize("value", ["0", "-1", "2.5", "true"])
def test_invalid_episode_count(config_path, value):
    """Refuser les quantités non positives ou non entières avant toute collecte."""
    with config_path.open("a", encoding="utf-8") as file:
        file.write(f"[collection]\nepisodes = {value}\n")
    with pytest.raises(ValueError, match="collection[.]episodes"):
        load_config(config_path)
