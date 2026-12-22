"""Vérifier les archives sans dépendre de l'installation locale de Git."""

import json
from datetime import datetime, timedelta
from unittest.mock import patch

from utils.experiment import named_directory, start_experiment


def test_archive(config_path):
    with patch("utils.experiment.subprocess.check_output", return_value="abc123\n"):
        config, directory = start_experiment(config_path)
    assert directory.parent == config_path.parent / "runs"
    assert (directory / "pipeline.toml").read_bytes() == config_path.read_bytes()
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["seed"] == config["experiment"]["seed"] == 17
    assert metadata["git_commit"] == "abc123"
    assert datetime.fromisoformat(metadata["started_at"]).utcoffset() == timedelta(0)


def test_distinct_runs(config_path):
    _, first = start_experiment(config_path)
    original = config_path.read_bytes()
    config_path.write_bytes(original.replace(b"17", b"18"))
    _, second = start_experiment(config_path)
    assert first != second
    assert (first / "pipeline.toml").read_bytes() == original
    assert (second / "pipeline.toml").read_bytes() == config_path.read_bytes()


def test_missing_git(config_path):
    with patch(
        "utils.experiment.subprocess.check_output", side_effect=FileNotFoundError
    ):
        _, directory = start_experiment(config_path)
    assert json.loads((directory / "metadata.json").read_text())["git_commit"] is None


def test_named_directories(tmp_path):
    """Réserver des dossiers successifs sans écraser un premier résultat."""
    first = named_directory(tmp_path, "essai")
    (first / "marker.txt").write_text("premier")
    second = named_directory(tmp_path, "essai")
    third = named_directory(tmp_path, "essai")
    assert [first.name, second.name, third.name] == ["essai", "essai-1", "essai-2"]
    assert (first / "marker.txt").read_text() == "premier"


def test_named_paired_directories(tmp_path):
    """Éviter une collision dans les résultats même si les données sont libres."""
    data, results = tmp_path / "data", tmp_path / "results"
    (results / "essai").mkdir(parents=True)
    (results / "essai" / "marker.txt").write_text("ancien")
    run = named_directory(results, "essai", paired_root=data)
    assert run == results / "essai-1"
    assert (data / run.name).is_dir()
    assert (results / "essai" / "marker.txt").read_text() == "ancien"


def test_default_directory_names(tmp_path):
    """Utiliser la minute courante et un suffixe en cas de collision."""
    with patch("utils.experiment.datetime") as clock:
        clock.now.return_value = datetime(2026, 12, 22, 9, 30, 45)
        first = named_directory(tmp_path)
        second = named_directory(tmp_path)
    assert first.name == "20261222_0930"
    assert second.name == "20261222_0930-1"
