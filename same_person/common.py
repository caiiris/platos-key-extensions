"""The people, the two questions about them, and the maps. Shared by the three experiments in this folder."""

import json
import random
import re
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from platos_key.data import MODELS as SPECS
from platos_key.data import Prompt, published_pair_layers
from platos_key.extract import encode_prompt, run_greedy
from platos_key.maps import PlatosKey
from scipy.optimize import linear_sum_assignment

import shared.linalg  # noqa: F401  (checked SVD)
from shared.language_models import DEVICE, free, load

HERE = Path(__file__).resolve().parent
CACHE, RESULTS = HERE / "cache", HERE / "results"
MODELS = ("qwen2.5-1.5b", "granite3.1-2b", "falcon3-7b", "qwen2.5-7b", "deepseek-7b", "mistral-7b")
DIRECTIONS = list(permutations(MODELS, 2))
LAYERS = published_pair_layers()  # the layers used by Cheng et al. for each pair

PEOPLE = json.loads((HERE / "data" / "people.json").read_text())
IDS = sorted(PEOPLE)

QUESTIONS = {"lang": "'s native language is", "job": "'s occupation is"}
LANGUAGES = "French English Russian German Italian Spanish Japanese Polish Swedish Hungarian Dutch Portuguese Turkish"
ANSWERS = {
    "lang": {x: x for x in LANGUAGES.split()},
    "job": {
        "politician": "politician|statesman|president|prime minister|senator",
        "actor": "actor|actress",
        "singer": "singer|vocalist",
        "composer": "composer",
        "painter": "painter|artist",
        "footballer": "footballer|football player|soccer player|football|soccer",
        "physicist": "physicist",
        "mathematician": "mathematician",
        "philosopher": "philosopher",
        "director": "director|filmmaker|film-maker",
        "writer": "writer|author|novelist|poet",
        "architect": "architect",
        "journalist": "journalist|reporter",
        "chess": "chess",
        "tennis": "tennis",
        "conductor": "conductor",
        "chemist": "chemist",
        "astronaut": "astronaut|cosmonaut",
    },
}
PATTERNS = {q: {k: re.compile(rf"\b(?:{v})", re.I) for k, v in d.items()} for q, d in ANSWERS.items()}


def grade(question, text):
    """The first language (or occupation) the answer mentions."""
    found = [(m.start(), k) for k, p in PATTERNS[question].items() if (m := p.search(text.split("\n")[0]))]
    return min(found)[1] if found else None


def group(person):
    return PEOPLE[person]["lang"], PEOPLE[person]["job"]


# ---------- models ----------


def encode(tok, name, question="lang"):
    """The name comes first, so its state is the same whichever question follows."""
    before = "Fact: " + name
    return encode_prompt(tok, Prompt(0, before + QUESTIONS[question], before, 0, len("Fact: ")))


def generate(model, tok, encoded, new=8, **kw):
    return run_greedy(model, tok, encoded, batch_size=64, max_new_tokens=new, device=DEVICE, **kw)


def layers_of(model):
    """Every layer this model is read or written at."""
    others = [m for m in MODELS if m != model]
    return sorted({LAYERS[model, m][0] for m in others} | {LAYERS[m, model][1] for m in others})


def states(model_name, label, names):
    """layer -> state at the end of each name. Saved under `label`."""
    file = CACHE / f"{label}_{model_name}.pt"
    if not file.exists():
        model, tok = load(SPECS[model_name])
        sites = [("resid", n) for n in layers_of(model_name)]
        out = generate(model, tok, [encode(tok, n) for n in names], new=1, record_sites=sites)
        file.parent.mkdir(exist_ok=True)
        torch.save(dict(names=names, layers={n: out.records[("resid", n, "subj")].float() for _, n in sites}), file)
        del model
        free()
    saved = torch.load(file)
    assert saved["names"] == names, f"{file.name} was made for other names; delete it"
    return saved["layers"]


def real_states(model_name):
    return states(model_name, "people", [PEOPLE[i]["name"] for i in IDS])


def knows(model_name):
    """question -> the model's answer about each person."""
    file = CACHE / f"answers_{model_name}.json"
    if not file.exists():
        model, tok = load(SPECS[model_name])
        out = {}
        for q in QUESTIONS:
            texts = generate(model, tok, [encode(tok, PEOPLE[i]["name"], q) for i in IDS]).gen_text
            out[q] = [grade(q, t) for t in texts]
        file.parent.mkdir(exist_ok=True)
        file.write_text(json.dumps(out))
        del model
        free()
    return json.loads(file.read_text())


def rows(people):
    index = {p: i for i, p in enumerate(IDS)}
    return [index[p] for p in people]


# ---------- people ----------


def keep_balanced(people, rng):
    """Drop people until everyone has a possible partner in every condition: at least two people per (language,
    occupation), and no such group larger than half of its language or its occupation."""
    people = list(people)
    while True:
        size = Counter(map(group, people))
        if any(n < 2 for n in size.values()):
            people = [p for p in people if size[group(p)] >= 2]
            continue
        langs, jobs = Counter(group(p)[0] for p in people), Counter(group(p)[1] for p in people)
        too_big = sorted(g for g, n in size.items() if 2 * n > min(langs[g[0]], jobs[g[1]]))
        if not too_big:
            return sorted(people)
        people.remove(rng.choice([p for p in people if group(p) == too_big[0]]))


def split(donor, recipient):
    """(fitting people, test people, the person each test person is swapped into), among people whose language
    and occupation both models know."""
    answers = [knows(m) for m in (donor, recipient)]
    known = [p for n, p in enumerate(IDS) if all(a[q][n] == PEOPLE[p][q] for a in answers for q in QUESTIONS)]
    rng = random.Random(f"crossover:{donor}:{recipient}")
    for_fitting = {p for p in known if random.Random(f"split:{p}").random() < 0.7}
    fit = keep_balanced([p for p in known if p in for_fitting], rng)
    rest = [p for p in known if p not in for_fitting]
    test = sorted(rng.sample(rest, min(300, len(rest))))
    into = [rng.choice([q for q in rest if group(q)[0] != group(p)[0] and group(q)[1] != group(p)[1]]) for p in test]
    return fit, test, into


# ---------- maps ----------


def partners(allowed, seed):
    """Match every person with someone else they are allowed to be matched with, at random."""
    cost = np.random.default_rng(seed).random(allowed.shape)
    cost[~allowed] = 1e6
    np.fill_diagonal(cost, 1e6)
    a, b = linear_sum_assignment(cost)
    assert cost[a, b].max() < 1e6, "someone has no possible partner"
    return b


def fit_maps(fit, X, Y, conditions=("same person", "both match")):
    """condition -> maps. The names are fixed, and only who is paired with whom changes. Wrong pairs are drawn twice."""
    lang, job = (np.array([PEOPLE[p][q] for p in fit]) for q in QUESTIONS)
    same_lang, same_job = lang[:, None] == lang[None], job[:, None] == job[None]
    allowed = {
        "language matches": same_lang & ~same_job,
        "occupation matches": ~same_lang & same_job,
        "both match": same_lang & same_job,
        "neither matches": ~same_lang & ~same_job,
    }
    return {
        c: [PlatosKey().fit(X, Y)]
        if c == "same person"
        else [PlatosKey().fit(X[partners(allowed[c], seed)], Y) for seed in range(2)]
        for c in conditions
    }


def same_group(people):
    return torch.tensor([[group(a) == group(b) for b in people] for a in people])


def retrieve(maps, X, Y, center, candidates):
    """For each row of X, how often its mapped state is closest (cosine) to the same row of Y among the candidates."""
    target = F.normalize(Y - center, dim=1)
    draws = []
    for m in maps:
        similarity = F.normalize(m.transform(X).float() - center, dim=1) @ target.T
        draws.append((similarity.masked_fill(~candidates, -9).argmax(1) == torch.arange(len(X))).numpy())
    return np.mean(draws, 0)


# ---------- averages ----------


class Average:
    """A mean over directions, with a bootstrap that resamples people once for all the directions they are in."""

    def __init__(self, mean, boot):
        self.mean, self.boot = mean, boot

    def __sub__(self, other):
        return Average(self.mean - other.mean, self.boot - other.boot)

    def summary(self):
        lo, hi = np.percentile(self.boot, [2.5, 97.5])
        return dict(mean=round(100 * float(self.mean), 1), ci95=[round(100 * float(lo), 1), round(100 * float(hi), 1)])


def average(everyone, results, draws=4000):
    """results: one (people, values) per direction. `people` can hold a tuple per value, for pairs of people."""
    index = {p: i for i, p in enumerate(sorted(everyone))}
    n = len(index)
    w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, draws).astype(float)
    means, boot = [], 0
    for people, values in results:
        at = np.array([[index[q] for q in (p if isinstance(p, tuple) else (p,))] for p in people])
        weight = w[:, at].prod(2)
        means.append(np.mean(values))
        boot = boot + weight @ np.asarray(values, float) / weight.sum(1) / len(results)
    return Average(np.mean(means), boot)


def by_group(people):
    out = defaultdict(list)
    for p in people:
        out[group(p)].append(p)
    return out
