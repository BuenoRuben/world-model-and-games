"""Lancer une collecte pour le jeu sélectionné dans pipeline.toml."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from time import perf_counter

from utils.collection import collect_episodes
from utils.config import DEFAULT_CONFIG, load_config
from utils.experiment import start_experiment


def summarize(episodes: list[dict], seconds: float) -> dict:
    """Résumer les durées en pas et la proportion de pas où chaque touche apparaît."""
    lengths = [episode["transitions"] for episode in episodes]
    steps = sum(lengths)
    keys = Counter()
    totals = Counter()
    for episode in episodes:
        keys.update(episode["key_counts"])
        totals.update(episode["diagnostics"])
    return {
        "episodes": len(lengths),
        "transitions": steps,
        "min_steps": min(lengths),
        "mean_steps": steps / len(lengths),
        "max_steps": max(lengths),
        "seconds": seconds,
        "npz_bytes": sum(episode["bytes"] for episode in episodes),
        "diagnostics": dict(totals),
        "key_frequencies": {key: count / steps for key, count in sorted(keys.items())},
    }


def collect(path: Path = DEFAULT_CONFIG, *, name: str = "_default") -> Path:
    """Archiver les paramètres et relier le manifeste aux résultats du lancement."""
    requested = load_config(path)["experiment"]
    root = path.resolve().parent / requested["data_dir"] / requested["game"]
    root = root / "collections"
    config, run = start_experiment(path, name=name, paired_root=root)
    experiment = config["experiment"]
    name = experiment["game"]
    module = import_module(f"environments.{name}.controller")
    parameters = module.Parameters()
    directory = root / run.name
    (run / "collection.json").write_text(
        json.dumps(asdict(parameters), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    target = config["collection"]["episodes"]
    print(f"{name} | graine {experiment['seed']} | {target} épisodes")
    episodes = []
    steps = 0
    start = last = perf_counter()
    for episode in collect_episodes(config, directory, parameters):
        episodes.append(episode)
        steps += episode["transitions"]
        now = perf_counter()
        if now - last >= 1 or len(episodes) == target:
            progress = f"{len(episodes)}/{target} épisodes | {steps} transitions"
            print(progress, flush=True)
            last = now
    summary = summarize(episodes, perf_counter() - start)
    (run / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Pas par épisode (min, moyenne, max) : {summary['min_steps']}, "
          f"{summary['mean_steps']:.1f}, {summary['max_steps']}")
    for key, value in summary["diagnostics"].items():
        print(f"{key} : {value}")
    print(f"{summary['seconds']:.2f} s | {summary['npz_bytes'] / 1e6:.2f} Mo de NPZ")
    print(f"Bilan dans {run / 'summary.json'}")
    manifest = {"run": run.name, "game": name, "episodes": episodes}
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="_default", help="Nom de la collecte")
    args = parser.parse_args()
    print(f"Épisodes enregistrés dans {collect(name=args.name)}")
