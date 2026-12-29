"""Plato's Key fitted on the right pairs of names, and on shuffled ones."""

import torch
from platos_key.eval import RandomRotationControl
from platos_key.maps import PlatosKey, drop_outlier_rows

import shared.linalg  # noqa: F401  (checked SVD)

from .facts import rng, shuffle_within


def fitting_facts(known):
    """One randomly chosen known fact per fitting entity. It only decides how the shuffles are grouped."""
    by_entity = {}
    for f in known:
        if f["split"] == "train":
            by_entity.setdefault(f["s"], []).append(f)
    r = rng("fit")
    return [r.choice(by_entity[s]) for s in sorted(by_entity)]


def fit(X, Y):
    keep, _ = drop_outlier_rows(X, Y, name="names")
    return PlatosKey().fit(X[keep], Y[keep])


def fit_all(X, Y, rows):
    """name -> list of maps. Every shuffle is drawn three times (five for the full shuffle)."""
    relation = [f["r"] for f in rows]
    answer = [(f["r"], f["a"]) for f in rows]
    shared = [i for i in range(len(rows)) if answer.count(answer[i]) >= 2]
    Xs, Ys, keys = X[shared], Y[shared], [answer[i] for i in shared]
    return {
        "key": [fit(X, Y)],
        "shuffle_all": [fit(X, Y[shuffle_within([0] * len(rows), f"shuffle_all{s}")]) for s in range(5)],
        "shuffle_relation": [fit(X, Y[shuffle_within(relation, f"shuffle_relation{s}")]) for s in range(3)],
        # Shuffling within an answer needs two names per answer, so its baseline is fitted on the same names.
        "key_shared_answers": [fit(Xs, Ys)],
        "shuffle_answer": [fit(Xs, Ys[shuffle_within(keys, f"answer{s}")]) for s in range(3)],
        "random_rotation": [RandomRotationControl(s).fit(X, Y) for s in range(3)],
    }


def to(states, layer, entities):
    index = {q: i for i, q in enumerate(states["entities"])}
    return states["layers"][layer][torch.tensor([index[q] for q in entities])]
