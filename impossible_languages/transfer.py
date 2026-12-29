"""Table 1: swap noun states from models of impossible languages into GPT-2.

    python -m impossible_languages.transfer

A noun's mapped state replaces GPT-2's state at another noun of the opposite number ("The dog" with the state
of "cats"). The swap works if GPT-2 then prefers the verb that agrees with the new noun. Verbs cannot tell
"cats" from "dogs", so we also look up which test noun is closest to the mapped state.
"""

import json
import random

import torch
import torch.nn.functional as F
from platos_key.maps import PlatosKey, drop_outlier_rows, haar_orthogonal

from .nouns import CACHE, CONTEXTS, DONORS, RESULTS, NounModel, load_nouns

DONOR_LAYERS, GPT2_LAYERS = (1, 2, 3, 4, 6), (1, 2, 3)


def row(noun, number, context):
    """Where a noun form in a context sits in the saved states."""
    return (2 * noun + number) * len(CONTEXTS) + context


def all_rows(nouns):
    return [row(n, number, k) for n in nouns for number in (0, 1) for k in range(len(CONTEXTS))]


def load_states(name, model, nouns):
    file = CACHE / f"{name}.pt"
    if not file.exists():
        prompts = [model.prompt(n[1 + number], k) for n in nouns for number in (0, 1) for k in range(len(CONTEXTS))]
        file.parent.mkdir(exist_ok=True)
        torch.save(model.states(prompts, sorted({*DONOR_LAYERS, *GPT2_LAYERS})), file)
    return torch.load(file)


def make_swaps(nouns, correct, rng, per_form):
    """(new noun, its number, old noun, context), where GPT-2 chooses the right verb on its own for all three:
    the new noun, and the singular and plural of the old one."""
    swaps = []
    for new in nouns:
        for number in (0, 1):
            for _ in range(per_form):
                k = rng.randrange(len(CONTEXTS))
                old = [n for n in nouns if n != new and correct[row(n, 1 - number, k)] and correct[row(n, number, k)]]
                if correct[row(new, number, k)] and old:
                    swaps.append((new, number, rng.choice(old), k))
    return swaps


def fit(X, Y):
    keep, _ = drop_outlier_rows(X, Y, name="nouns")
    return PlatosKey().fit(X[keep], Y[keep]), X[keep], Y[keep]


def main():
    tok, nouns, split = load_nouns()
    gpt2 = NounModel("gpt2", tok)
    states = {"gpt2": load_states("gpt2", gpt2, nouns)}
    prompts = [gpt2.prompt(n[1 + number], k) for n in nouns for number in (0, 1) for k in range(len(CONTEXTS))]
    is_plural = torch.tensor([number == 1 for _ in nouns for number in (0, 1) for _ in CONTEXTS])
    correct = (gpt2.prefers_are(prompts) == is_plural).tolist()

    rng = random.Random(0)
    select = make_swaps(split["select"], correct, rng, 1)[::2]
    test = make_swaps(split["test"], correct, rng, 2)
    fit_rows, new_rows = all_rows(split["fit"]), [row(new, number, k) for new, number, _, k in test]
    number = torch.tensor([number for _, number, _, _ in test])

    def right_verb(swaps, layer, values):
        old = [gpt2.prompt(nouns[n][2 - number], k) for _, number, n, k in swaps]
        plural = torch.tensor([number == 1 for _, number, _, _ in swaps])
        return float((gpt2.prefers_are(old, layer, values) == plural).float().mean())

    results = {"swaps": len(test), "donors": {}}
    for donor in DONORS:
        model = NounModel(donor, tok)
        X_all, Y_all = load_states(donor, model, nouns), states["gpt2"]

        best = None
        for a in DONOR_LAYERS:
            for b in GPT2_LAYERS:
                key = fit(X_all[a][fit_rows], Y_all[b][fit_rows])[0]
                rows = [row(new, number, k) for new, number, _, k in select]
                score = right_verb(select, b, key.transform(X_all[a][rows]))
                if best is None or score > best[0]:
                    best = score, a, b
        _, a, b = best

        key, X, Y = fit(X_all[a][fit_rows], Y_all[b][fit_rows])
        random_key = PlatosKey().fit(X, Y)
        random_key.R_core = haar_orthogonal(768, 768, seed=1)
        fit_plural = is_plural[fit_rows]
        by_number = torch.stack([Y_all[b][fit_rows][fit_plural == p].mean(0) for p in (False, True)])
        new = X_all[a][new_rows]

        # Exact noun: nearest of GPT-2's states for all 820 test forms, in the same context.
        found = []
        for k in range(len(CONTEXTS)):
            rows = [row(n, num, k) for n in split["test"] for num in (0, 1)]
            mapped = F.normalize(key.transform(X_all[a][rows]) - Y.mean(0), dim=1)
            targets = F.normalize(Y_all[b][rows] - Y.mean(0), dim=1)
            found.append(((mapped @ targets.T).argmax(1) == torch.arange(len(rows))).float().mean())

        results["donors"][donor] = r = dict(
            layers=[a, b],
            verb=right_verb(test, b, key.transform(new)),
            verb_random_rotation=right_verb(test, b, random_key.transform(new)),
            verb_average_state_of_that_number=right_verb(test, b, by_number[number]),
            exact_noun=float(torch.stack(found).mean()),
        )
        if donor == "shuffled":  # how often this model itself puts "are" after a plural noun
            rows = [r for r in all_rows(split["test"]) if is_plural[r]]
            own = [model.prompt(nouns[r // len(CONTEXTS) // 2][2], r % len(CONTEXTS)) for r in rows]
            r["donor_prefers_are_after_plural"] = float(model.prefers_are(own).float().mean())
        print(donor, r, flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "transfer.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
