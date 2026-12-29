"""Reproduce 30 of the transfer scores in Plato's Key: every direction between six English models.

    python -m replication.run      # downloads about 70 GB of models

Everything about the method (facts, layers, prompts, grading) comes from the platos_key package.
"""

import csv
import json
from itertools import permutations
from pathlib import Path

import platos_key.data
import torch
from platos_key.data import MODELS as SPECS
from platos_key.data import load_facts, published_pair_layers
from platos_key.eval import Condition, build_contexts, evaluate_conditions, load_fit_states
from platos_key.extract import ActivationStore, both_recall_rows, extract_model, split_rows
from platos_key.maps import PlatosKey

import shared.linalg  # noqa: F401  (checked SVD)
from shared.language_models import DEVICE, free, load

HERE = Path(__file__).resolve().parent
CACHE, RESULTS = HERE / "cache", HERE / "results"
MODELS = ("qwen2.5-1.5b", "qwen2.5-7b", "granite3.1-2b", "falcon3-7b", "mistral-7b", "deepseek-7b")
LAYERS = published_pair_layers()
PUBLISHED = Path(platos_key.data.__file__).resolve().parents[2] / "results" / "transfer_12x12.csv"


def record(name, facts):
    """Save what the model knows and its state at the end of each name."""
    others = [m for m in MODELS if m != name]
    layers = sorted({LAYERS[name, m][0] for m in others} | {LAYERS[m, name][1] for m in others})
    store = ActivationStore(CACHE, name)
    if store.exists() and all(store.path("resid", "subj", n).exists() for n in layers):
        return
    model, tok = load(SPECS[name])
    extract_model(
        model, tok, facts, SPECS[name], CACHE, layers=layers, positions=("subj",), batch_size=64, device=DEVICE
    )
    del model
    free()


def transfer(donor, recipient, facts, model, tok):
    a, b = LAYERS[donor, recipient]
    fit = load_fit_states(facts, CACHE, donor, recipient, "resid", "subj", a, b)
    known = ActivationStore(CACHE, recipient).native()["correct"]
    test = both_recall_rows(CACHE, [donor, recipient], "test")
    contexts = build_contexts(facts, test, tok, "counterfactual", known, split_rows(CACHE, "test"), 0)
    result = evaluate_conditions(
        model, tok, facts, contexts, [Condition("map:rotation", "map", PlatosKey().fit(fit.Z_A, fit.Z_B))],
        donor_states=ActivationStore(CACHE, donor).load("resid", "subj", a, contexts.rows), donor_rows=contexts.rows,
        own_states=ActivationStore(CACHE, recipient).load("resid", "subj", b, contexts.rows),
        site="resid", layer=b, batch_size=64, max_new_tokens=24, device=DEVICE,
    )  # fmt: skip
    return result["conditions"]["map:rotation"]["correct"]


def main():
    facts = load_facts()
    for name in MODELS:
        record(name, facts)
    folder = CACHE / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    for recipient in MODELS:
        todo = [d for d in MODELS if d != recipient and not (folder / f"{d}__{recipient}.json").exists()]
        if todo:
            model, tok = load(SPECS[recipient])
            for donor in todo:
                score = transfer(donor, recipient, facts, model, tok)
                (folder / f"{donor}__{recipient}.json").write_text(json.dumps(score))
                print(f"{donor} to {recipient}: {score['acc']:.1%}", flush=True)
            del model
            free()

    with PUBLISHED.open() as f:
        published = {(r["donor"], r["recipient"]): r for r in csv.DictReader(f)}
    rows = []
    for donor, recipient in permutations(MODELS, 2):
        score = json.loads((folder / f"{donor}__{recipient}.json").read_text())
        paper = published[donor, recipient]
        rows.append(
            dict(
                donor=donor, recipient=recipient, donor_layer=LAYERS[donor, recipient][0],
                recipient_layer=LAYERS[donor, recipient][1], paper_n=paper["n_eval"], reproduced_n=score["n"],
                correct=score["n_correct"], paper_acc=paper["transfer_acc"], reproduced_acc=score["acc"],
                delta_pp=round(100 * (score["acc"] - float(paper["transfer_acc"])), 4),
            )
        )  # fmt: skip
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "replication.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with torch.no_grad():
        main()
