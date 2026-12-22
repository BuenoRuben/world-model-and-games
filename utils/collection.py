"""Exécuter des épisodes complets sans fenêtre ni attente entre les pas."""

from collections import Counter
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from random import Random

from utils.recording import Recorder


def episode_seeds(seed: int, count: int):
    """Tirer sans remise une graine de jeu et une de contrôleur par épisode."""
    seeds = iter(Random(seed).sample(range(2**63 - 1), 2 * count))
    return zip(seeds, seeds)


def collect_episodes(config: dict, directory: Path, parameters):
    """Produire un fichier par épisode et signaler chaque sauvegarde à l'appelant."""
    experiment = config["experiment"]
    name = experiment["game"]
    settings = config.get("games", {}).get(name, {})
    create_game = import_module(f"environments.{name}.game").create_game
    controller = import_module(f"environments.{name}.controller").Controller
    module = f"environments.{name}.diagnostics"
    observer = import_module(module).Diagnostics if find_spec(module) else None
    seeds = episode_seeds(experiment["seed"], config["collection"]["episodes"])
    for number, (game_seed, controller_seed) in enumerate(seeds, start=1):
        game = create_game(settings, game_seed)
        agent = controller(controller_seed, parameters)
        episode = config | {"experiment": experiment | {"seed": game_seed}}
        recorder = Recorder(episode, game.render().numpy())
        diagnostics = observer(game) if observer else None
        done = False
        while not done:
            keys = agent.choose_action(game)
            frame, done = game.step(keys)
            recorder.append(keys, frame.numpy())
            if diagnostics:
                diagnostics.observe(game)
        path = recorder.save(directory / f"{number:06d}.npz")
        yield {
            "file": path.name,
            "seed": game_seed,
            "controller_seed": controller_seed,
            "transitions": len(recorder.actions),
            "bytes": path.stat().st_size,
            "key_counts": Counter(key for keys in recorder.actions for key in keys),
            "diagnostics": diagnostics.result(game) if diagnostics else {},
        }
