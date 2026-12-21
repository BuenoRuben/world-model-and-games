"""Exécuter des épisodes complets sans fenêtre ni attente entre les pas."""

from importlib import import_module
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
    seeds = episode_seeds(experiment["seed"], config["collection"]["episodes"])
    for number, (game_seed, controller_seed) in enumerate(seeds, start=1):
        game = create_game(settings, game_seed)
        agent = controller(controller_seed, parameters)
        episode = config | {"experiment": experiment | {"seed": game_seed}}
        recorder = Recorder(episode, game.render().numpy())
        done = False
        while not done:
            keys = agent.choose_action(game)
            frame, done = game.step(keys)
            recorder.append(keys, frame.numpy())
        path = recorder.save(directory / f"{number:06d}.npz")
        yield {
            "file": path.name,
            "seed": game_seed,
            "controller_seed": controller_seed,
            "transitions": len(recorder.actions),
        }
