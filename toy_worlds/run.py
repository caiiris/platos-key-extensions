"""Train and score the toy worlds.

    python -m toy_worlds.run list
    python -m toy_worlds.run train teams ladder      # or: train all
    python -m toy_worlds.run train ring_w512 --model 3
    python -m toy_worlds.run score teams ladder      # writes results/<experiment>.json
    python -m toy_worlds.run export                  # states for the figures

Finished models are kept, so training can be stopped and restarted.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import transfer
from .experiments import ACCURATE, EXPERIMENTS
from .model import DEVICE, Transformer
from .train import train

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def path(checkpoints, name, model):
    return checkpoints / name / f"{model}.pt"


def load(checkpoints, name, model):
    e = EXPERIMENTS[name]
    net = Transformer(e.build(model).vocab, e.width)
    net.load_state_dict(torch.load(path(checkpoints, name, model), map_location="cpu", weights_only=True))
    return net.to(DEVICE).eval()


def train_model(checkpoints, name, model):
    file = path(checkpoints, name, model)
    if file.exists():
        return
    e, world = EXPERIMENTS[name], EXPERIMENTS[name].build(model)
    for attempt in range(10 if e.retry else 1):
        start = time.time()
        init_seed, batch_seed = (seed + 100 * attempt for seed in e.seeds[model])
        net = train(world, e.width, e.learning_rate, init_seed, batch_seed)
        score = transfer.accuracy(net, world, world.new_people)
        print(f"{name} {model}: {score:.1%} on new pairs of people ({time.time() - start:.0f}s)", flush=True)
        if score >= ACCURATE or not e.retry:
            file.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, file)
            return
    raise RuntimeError(f"{name} {model} stayed under {ACCURATE:.0%} after ten tries")


def score(checkpoints, name):
    e = EXPERIMENTS[name]
    nets = [load(checkpoints, name, i) for i in range(len(e.seeds))]
    models = [transfer.describe(e.build(i), net) for i, net in enumerate(nets)]
    if name == "tree":
        for i, m in enumerate(models):
            m["branch_spread"] = transfer.branch_spread(e.build(i), transfer.person_states(nets[i])[1])
    pairs = []
    for k, (i, j) in enumerate(e.pairs):
        result = transfer.compare(e.build(i), (nets[i], nets[j]), e.ranks, e.penalties, e.shuffled_teams, seed=100 + k)
        pairs.append(dict(models=[i, j], **result))
    out = dict(
        parameters=sum(p.numel() for p in nets[0].parameters()),
        opponent_only=transfer.opponent_only(e.build(0)),
        models=models,
        pairs=pairs,
    )
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{name}: key {np.mean([p['key'] for p in pairs]):.1%}, ridge {np.mean([p['ridge'] for p in pairs]):.1%}, "
          f"agreement {np.mean([p['agreement'] for p in pairs]):.2f}", flush=True)  # fmt: skip


def export(checkpoints):
    """Save what the figures need, so they can be drawn without the models."""
    centers, states = {}, {}
    for name in ("ladder", "teams", "ring_and_membership", "membership_twice", "ring_first", "random_first"):
        world = EXPERIMENTS[name].build(0)
        if world.graph is not None:
            centers[f"{name}_graph"] = world.graph.numpy()
        for i in range(len(EXPERIMENTS[name].seeds)):
            Z = transfer.person_states(load(checkpoints, name, i))[1]
            centers[f"{name}_{i}"] = transfer.team_centers(world, Z).numpy()
    for name in ("line", "ladder", "sphere", "teams", "tree"):
        # the pair of models whose score is closest to the average
        pairs = json.loads((RESULTS / f"{name}.json").read_text())["pairs"]
        gaps = np.array([p["key"] for p in pairs])
        for k, i in enumerate(pairs[int(np.abs(gaps - gaps.mean()).argmin())]["models"]):
            states[f"{name}_{k + 1}"] = transfer.person_states(load(checkpoints, name, i))[1].numpy()
    np.savez_compressed(RESULTS / "team_centers.npz", **centers)
    np.savez_compressed(RESULTS / "figure_states.npz", **states)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("list", "train", "score", "export"))
    parser.add_argument("experiments", nargs="*")
    parser.add_argument("--model", type=int, help="train only this model")
    parser.add_argument("--checkpoints", type=Path, default=HERE / "checkpoints")
    args = parser.parse_args()

    if args.command == "list":
        for name, e in EXPERIMENTS.items():
            print(f"{name:30}{len(e.seeds):3} models, width {e.width}")
        return
    if args.command == "export":
        export(args.checkpoints)
        return
    RESULTS.mkdir(exist_ok=True)
    names = list(EXPERIMENTS) if args.experiments == ["all"] else args.experiments
    for name in names:
        if args.command == "score":
            score(args.checkpoints, name)
            continue
        for i in range(len(EXPERIMENTS[name].seeds)) if args.model is None else [args.model]:
            train_model(args.checkpoints, name, i)


if __name__ == "__main__":
    main()
