"""Configurations temporaires partagées par les tests."""

import pytest

from utils import config


@pytest.fixture
def config_path(tmp_path, monkeypatch):
    """Créer un jeu sans paramètres et isoler tous les résultats du projet."""
    environments = tmp_path / "environments"
    (environments / "demo").mkdir(parents=True)
    monkeypatch.setattr(config, "ENVIRONMENTS", environments)
    path = tmp_path / "params.toml"
    path.write_text(
        """[experiment]
game = "demo"
seed = 17
results_dir = "runs"
[dynamics]
history_length = 4
[dataset]
train_fraction = 0.8
validation_fraction = 0.1
test_fraction = 0.1
""",
        encoding="utf-8",
    )
    return path
