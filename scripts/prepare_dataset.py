"""Préparer les partitions d'une collecte pour l'apprentissage."""

import argparse
import json
import os
from pathlib import Path

from utils.config import DEFAULT_CONFIG, load_config
from utils.dataset import prepare_actions, split_episodes
from utils.experiment import named_directory


def prepare_dataset(collection: Path, name: str = "_default",
                    path: Path = DEFAULT_CONFIG) -> Path:
    """Enregistrer les partitions avec des références vers les épisodes d'origine."""
    config = load_config(path)
    experiment = config["experiment"]
    root = path.resolve().parent / experiment["data_dir"] / experiment["game"]
    if not collection.is_dir():
        collection = root / "collections" / collection
    collection = collection.resolve()
    manifest = json.loads((collection / "manifest.json").read_text(encoding="utf-8"))
    if manifest["game"] != experiment["game"]:
        raise ValueError("Le jeu de la collecte diffère du jeu configuré")
    settings = config["dataset"]
    seed = settings.get("split_seed", experiment["seed"])
    partitions = split_episodes(manifest["episodes"], settings, seed)
    directory = named_directory(root / "datasets", name)
    features = prepare_actions(collection, directory, manifest["episodes"],
                               manifest["game"])
    splits = {
        "version": 1,
        "history_length": config["dynamics"]["history_length"],
        **features,
        "collection": os.path.relpath(collection, directory),
        "game": manifest["game"],
        "split_seed": seed,
        "fractions": {key: value for key, value in settings.items()
                      if key.endswith("_fraction")},
        "splits": {
            split: [{key: row[key] for key in ("file", "seed", "transitions")}
                    for row in rows]
            for split, rows in partitions.items()
        },
    }
    (directory / "pipeline.toml").write_bytes(path.read_bytes())
    (directory / "splits.json").write_text(
        json.dumps(splits, indent=2), encoding="utf-8"
    )
    for split, rows in partitions.items():
        steps = sum(row["transitions"] for row in rows)
        print(f"{split} : {len(rows)} épisodes, {steps} transitions")
    return directory


def main() -> None:
    """Sélectionner la collecte et choisir le nom du nouveau dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--name", default="_default")
    args = parser.parse_args()
    print(f"Dataset préparé dans {prepare_dataset(args.collection, args.name)}")


if __name__ == "__main__":
    main()
