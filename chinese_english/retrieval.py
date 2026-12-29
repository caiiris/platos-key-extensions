"""Is a mapped state closest to the same entity, among entities with the same answer?

python -m chinese_english.retrieval      # after chinese_english.transfer
"""

import json
import random

import numpy as np
import torch
import torch.nn.functional as F

from shared.bootstrap import interval

from .facts import RESULTS
from .maps import fit_all, fitting_facts, to
from .transfer import setup


def main():
    _, known, states = setup()
    layers = json.loads((RESULTS / "transfer.json").read_text())
    rows = fitting_facts(known)
    names = [f["s"] for f in rows]

    facts_of, having = {}, {}
    for f in known:
        if f["split"] == "test":
            facts_of.setdefault(f["s"], []).append((f["r"], f["a"]))
            having.setdefault((f["r"], f["a"]), set()).add(f["s"])
    test = sorted(facts_of)
    r = random.Random("scripts")
    fact = {}
    for s in test:  # one fact per entity, shared with at least one other entity
        choices = [k for k in facts_of[s] if len(having[k]) > 1]
        if choices:
            fact[s] = r.choice(choices)
    queries = list(fact)
    candidates = torch.tensor([[t in having[fact[s]] for t in test] for s in queries])
    right = torch.tensor([test.index(s) for s in queries])

    results = {"entities": len(queries)}
    for donor, recipient in (("en", "zh"), ("zh", "en")):
        a, b = layers[f"{donor}_to_{recipient}"]["layers"]
        X, Y = to(states[donor], a, names), to(states[recipient], b, names)
        own = F.normalize(to(states[recipient], b, test).float() - Y.mean(0).float(), dim=1)
        hit = {"chance": (1 / candidates.sum(1)).numpy()}
        for name, maps in fit_all(X, Y, rows).items():
            draws = []
            for m in maps:
                mapped = F.normalize(m.transform(to(states[donor], a, queries)).float() - Y.mean(0).float(), dim=1)
                nearest = (mapped @ own.T).masked_fill(~candidates, -9).argmax(1)
                draws.append((nearest == right).numpy())
            hit[name] = np.mean(draws, 0)
        results[f"{donor}_to_{recipient}"] = {k: dict(mean=float(v.mean()), ci95=interval(v)) for k, v in hit.items()}
        print(f"{donor} to {recipient}", {k: f"{v.mean():.1%}" for k, v in hit.items()}, flush=True)
    (RESULTS / "retrieval.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
