"""Table 5: does a map need the right people, or only people who share the right facts?

    python -m same_person.answers

For each of the 30 directions between six English models, Plato's Key is fitted five times on the same names,
changing only who each person is paired with. New people's states are then swapped in, and the recipient is
asked for their native language and their occupation.
"""

import json

import numpy as np
import torch
from platos_key.data import MODELS as SPECS
from platos_key.extract import PatchSpec

from shared.language_models import free, load

from .common import (
    CACHE,
    DIRECTIONS,
    LAYERS,
    MODELS,
    PEOPLE,
    QUESTIONS,
    RESULTS,
    average,
    encode,
    fit_maps,
    generate,
    grade,
    real_states,
    retrieve,
    rows,
    same_group,
    split,
)

CONDITIONS = ("same person", "both match", "language matches", "occupation matches", "neither matches")


def run(donor, recipient, model, tok):
    a, b = LAYERS[donor, recipient]
    fit, test, into = split(donor, recipient)
    X, Y = real_states(donor)[a], real_states(recipient)[b]
    center = Y[rows(fit)].mean(0)
    maps = fit_maps(fit, X[rows(fit)], Y[rows(fit)], CONDITIONS)
    values = {c: [m.transform(X[rows(test)]).float() for m in ms] for c, ms in maps.items()}
    values["own state"] = [Y[rows(test)]]

    out = dict(donor=donor, recipient=recipient, layers=[a, b], fitting_people=len(fit), test=test, correct={})
    for q in QUESTIONS:
        encoded = [encode(tok, PEOPLE[p]["name"], q) for p in into]
        for c, draws in values.items():
            hits = []
            for v in draws:
                patch = PatchSpec("resid", b, [e.subj_idx for e in encoded], v)
                texts = generate(model, tok, encoded, patch=patch).gen_text
                hits.append([grade(q, t) == PEOPLE[p][q] for t, p in zip(texts, test)])
            out["correct"][f"{c} | {q}"] = np.mean(hits, 0).tolist()
    candidates = same_group(test)
    out["candidates"] = candidates.sum(1).tolist()
    out["retrieved"] = {
        c: retrieve(ms, X[rows(test)], Y[rows(test)], center, candidates).tolist() for c, ms in maps.items()
    }
    return out


def summarize(results):
    everyone = {p for r in results for p in r["test"]}
    table = {}
    for key in results[0]["correct"]:
        table[key] = average(everyone, [(r["test"], r["correct"][key]) for r in results]).summary()
    # Retrieval only counts people who share both answers with someone else.
    for c in (*results[0]["retrieved"], "chance"):
        each = []
        for r in results:
            keep = [i for i, n in enumerate(r["candidates"]) if n > 1]
            values = r["retrieved"][c] if c != "chance" else [1 / n for n in r["candidates"]]
            each.append(([r["test"][i] for i in keep], [values[i] for i in keep]))
        table[f"{c} | retrieval"] = average(everyone, each).summary()
    return dict(people=len(everyone), directions=len(results), percent=table)


def main():
    folder = CACHE / "answers"
    folder.mkdir(parents=True, exist_ok=True)
    for recipient in MODELS:
        todo = [d for d, r in DIRECTIONS if r == recipient and not (folder / f"{d}__{r}.json").exists()]
        for name in (*todo, recipient) if todo else ():  # record states first, so one model is loaded at a time
            real_states(name)
            split(name, recipient if name != recipient else todo[0])
        if todo:
            model, tok = load(SPECS[recipient])
            for donor in todo:
                r = run(donor, recipient, model, tok)
                (folder / f"{donor}__{recipient}.json").write_text(json.dumps(r))
                print(f"{donor} to {recipient}", {k: f"{np.mean(v):.0%}" for k, v in r["correct"].items()}, flush=True)
            del model
            free()
    results = [json.loads((folder / f"{d}__{r}.json").read_text()) for d, r in DIRECTIONS]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "answers.json").write_text(json.dumps(summarize(results), indent=1) + "\n")


if __name__ == "__main__":
    with torch.no_grad():
        main()
