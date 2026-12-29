"""Table 5, last column: does retrieval find the person, or only the name? Tested on people who do not exist.

    python -m same_person.made_up

Test people who share a language and an occupation trade surnames (Yasuo Fukuda becomes Yasuo Kaifu). The maps
are fitted on real people only. The second half asks which part of the name matters, by comparing made-up people
who share a first name or a surname, with names written as usual and surname first.
"""

import json
import random

import torch
import torch.nn.functional as F

from .common import (
    DIRECTIONS,
    IDS,
    LAYERS,
    MODELS,
    PEOPLE,
    RESULTS,
    average,
    by_group,
    fit_maps,
    group,
    real_states,
    retrieve,
    same_group,
    split,
    states,
)

REAL_NAMES = {p["name"] for p in PEOPLE.values()}


def surname(name):
    return name.rsplit(" ", 1)[1]


def surname_first(name):
    first, _, last = name.rpartition(" ")
    return f"{last} {first}".strip().rstrip('."')  # some tokenizers merge a final period with the 's that follows


def trade_surnames(people, seed):
    """person -> made-up name. Groups with no way to trade are left out."""
    rng, out = random.Random(seed), {}
    for members in by_group(people).values():
        for _ in range(500):
            others = members[:]
            rng.shuffle(others)
            old, new = ([PEOPLE[p]["name"] for p in x] for x in (members, others))
            made = [f"{a.rsplit(' ', 1)[0]} {surname(b)}" for a, b in zip(old, new)]
            changed = all(surname(a) != surname(b) for a, b in zip(old, new))
            if changed and not set(made) & REAL_NAMES and len(set(made)) == len(made):
                out.update(zip(members, made))
                break
    return out


def made_up_people(donor, recipient):
    """Two draws of made-up names for the test people of one direction."""
    test = [p for p in split(donor, recipient)[1] if " " in PEOPLE[p]["name"]]
    test = [p for members in by_group(test).values() if len(members) > 1 for p in members]
    test.sort()
    return [trade_surnames(test, f"{(donor, recipient)}{draw}") for draw in range(2)]


def similar_pairs(draws):
    """Pairs of made-up people in the same group who share a surname, or the first name."""
    out = {"share a surname": [], "share a first name": []}
    for p, a in draws[0].items():
        for q, b in draws[1].items():
            if group(p) == group(q) and a != b:
                if p != q and surname(a) == surname(b):
                    out["share a surname"].append(((p, q), a, b))
                if p == q and surname(a) != surname(b):
                    out["share a first name"].append(((p,), a, b))
    return out


def pick_right(maps, center, donor, recipient, pairs):
    """How often each of two mapped states is closer to its own name than to the other one."""
    a, b = ([x[i] for x in pairs] for i in (1, 2))
    y1, y2 = (F.normalize(recipient(n) - center, dim=1) for n in (a, b))
    total = 0
    for m in maps:
        x1, x2 = (F.normalize(m.transform(donor(n)).float() - center, dim=1) for n in (a, b))
        right = ((x1 * y1).sum(1) > (x1 * y2).sum(1)).float() + ((x2 * y2).sum(1) > (x2 * y1).sum(1)).float()
        total = total + right.numpy() / 2 / len(maps)
    return total


def main():
    made = {d: made_up_people(*d) for d in DIRECTIONS}
    names = {m: sorted({n for d in DIRECTIONS if m in d for x in made[d] for n in x.values()}) for m in MODELS}

    def reader(model, layer, flipped):
        """A function from names to states."""
        everyone = [PEOPLE[i]["name"] for i in IDS] + names[model]
        if flipped:
            Z = states(model, "surname_first", [surname_first(n) for n in everyone])[layer]
        else:
            Z = torch.cat([real_states(model)[layer], states(model, "made_up", names[model])[layer]])
        index = {n: i for i, n in enumerate(everyone)}
        return lambda wanted: Z[[index[n] for n in wanted]]

    found = {}  # measure -> one (people, values) per direction
    for d in DIRECTIONS:
        fit = split(*d)[0]
        fit_names = [PEOPLE[p]["name"] for p in fit]
        for flipped in (False, True):
            donor, recipient = (reader(m, layer, flipped) for m, layer in zip(d, LAYERS[d]))
            X, Y = donor(fit_names), recipient(fit_names)
            maps, center = fit_maps(fit, X, Y), Y.mean(0)
            order = "surname first" if flipped else "usual order"
            for kind, pairs in similar_pairs(made[d]).items():
                right = pick_right(maps["same person"], center, donor, recipient, pairs)
                found.setdefault(f"{order} | {kind}", []).append(([p[0] for p in pairs], right))
            if flipped:
                continue
            for condition, ms in maps.items():
                for kind in ("real", "made up"):
                    people, values = [], []
                    for x in made[d]:
                        ids = list(x)
                        n = [PEOPLE[p]["name"] for p in ids] if kind == "real" else [x[p] for p in ids]
                        people += ids
                        values += retrieve(ms, donor(n), recipient(n), center, same_group(ids)).tolist()
                    found.setdefault(f"{condition} | {kind}", []).append((people, values))
        print("scored", *d, flush=True)

    everyone = {p for people, _ in found["same person | real"] for p in people}
    table = {k: average(everyone, v) for k, v in found.items()}
    table["same person | real - made up"] = table["same person | real"] - table["same person | made up"]
    # The same gap for the most, middle and least famous third, by number of Wikipedia links. People tied at a cutoff
    # stay together. Famous people are known by more models, so they are tested in more directions.
    links = {p: PEOPLE[p]["links"] for p in everyone}
    ranked = sorted(links.values(), reverse=True)
    high, low = ranked[len(ranked) // 3], ranked[2 * len(ranked) // 3]
    thirds = {
        "most": {p for p, n in links.items() if n > high},
        "middle": {p for p, n in links.items() if low < n <= high},
        "least": {p for p, n in links.items() if n <= low},
    }
    sizes = {}
    for name, third in thirds.items():
        gap = []
        for kind in ("real", "made up"):
            some = []
            for people, values in found[f"same person | {kind}"]:
                keep = [i for i, p in enumerate(people) if p in third]
                some.append(([people[i] for i in keep], [values[i] for i in keep]))
            gap.append(average(everyone, some))
        table[f"same person | real - made up | {name} famous third"] = gap[0] - gap[1]
        sizes[name] = dict(people=len(third), tests=sum(len(people) for people, _ in some))
    out = dict(people=len(everyone), fame_thirds=sizes, percent={k: v.summary() for k, v in table.items()})
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "made_up.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
