"""Do models match one person's two names, such as "Jean-Baptiste Poquelin" and "Molière"?

    python -m same_person.two_names

168 people whose birth name shares no word with the name they are known by. Candidates have the same sex and
share a language and an occupation.
"""

import json

import numpy as np
import torch
import torch.nn.functional as F

from .common import (
    DIRECTIONS,
    HERE,
    LAYERS,
    PEOPLE,
    RESULTS,
    by_group,
    fit_maps,
    group,
    real_states,
    rows,
    split,
    states,
)

TWO_NAMES = json.loads((HERE / "data" / "two_names.json").read_text())


def alike(a, b):
    return a["sex"] == b["sex"] and bool(set(a["langs"]) & set(b["langs"])) and bool(set(a["jobs"]) & set(b["jobs"]))


def main():
    ids = sorted(TWO_NAMES)
    n = len(ids)
    known_as, birth = ([TWO_NAMES[i][k] for i in ids] for k in ("name", "birth"))
    candidates = torch.tensor([[alike(TWO_NAMES[i], TWO_NAMES[j]) for j in ids] for i in ids])

    found = {"same person": [], "both match": [], "within one model": []}
    for d in DIRECTIONS:
        (a, b), (donor, recipient) = LAYERS[d], d
        people = [p for p in split(*d)[0] if p not in TWO_NAMES and PEOPLE[p]["name"] not in known_as]
        size = by_group(people)
        people = [p for p in people if len(size[group(p)]) > 1]
        X, Y = real_states(donor)[a][rows(people)], real_states(recipient)[b][rows(people)]
        center = Y.mean(0)
        read = {m: {k: states(m, k, names) for k, names in (("known_as", known_as), ("birth", birth))} for m in d}
        maps = fit_maps(people, X, Y)
        for condition in found:
            hits = []
            for source, target in (("birth", "known_as"), ("known_as", "birth")):
                if condition == "within one model":
                    mapped = [read[recipient][source][b]]
                else:
                    mapped = [m.transform(read[donor][source][a]).float() for m in maps[condition]]
                Z = F.normalize(read[recipient][target][b] - center, dim=1)
                for v in mapped:
                    near = (F.normalize(v - center, dim=1) @ Z.T).masked_fill(~candidates, -9).argmax(1)
                    hits.append((near == torch.arange(n)).numpy())
            found[condition].append(np.mean(hits, 0))
        print("scored", *d, flush=True)

    values = {k: np.mean(v, 0) for k, v in found.items()}
    values["chance"] = (1 / candidates.sum(1)).numpy()
    values["same person - both match"] = values["same person"] - values["both match"]
    values["same person - chance"] = values["same person"] - values["chance"]
    links = np.array([TWO_NAMES[i]["links"] for i in ids])
    w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, 5000).astype(float)
    out = {}
    halves = {
        "": links > 0,
        " | more famous half": links > np.median(links),
        " | less famous half": links <= np.median(links),
    }
    for half, keep in halves.items():
        for name, v in values.items():
            boot = (w[:, keep] @ v[keep]) / w[:, keep].sum(1)
            ci = [round(100 * float(x), 1) for x in np.percentile(boot, [2.5, 97.5])]
            out[name + half] = dict(mean=round(100 * float(v[keep].mean()), 1), ci95=ci)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "two_names.json").write_text(json.dumps(dict(people=n, percent=out), indent=1) + "\n")


if __name__ == "__main__":
    main()
