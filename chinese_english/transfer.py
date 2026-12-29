"""Figure 4: swap entity states between an English-only and a Chinese-only model.

    python -m chinese_english.transfer

1. Ask each model all 29,611 facts in its own language, and keep the ones both get right.
2. Save each model's state at the end of every name.
3. Choose the two layers on 200 validation swaps.
4. Run the 525 test swaps in each direction.
"""

import json

import numpy as np
import platos_key.extract as extract
import torch
from platos_key.data import Prompt
from platos_key.extract import PatchSpec, TokenizerPrefixError, encode_prompt, run_greedy

from shared.bootstrap import interval
from shared.language_models import DEVICE, free, load

from .facts import CACHE, LEAD, MODELS, RESULTS, Facts, make_swaps, prompt, rng
from .maps import fit, fit_all, fitting_facts, to

# Attention knockout (platos_key.layers.circuit_report) showed that names are read out by these layers.
DONOR_LAYERS, RECIPIENT_LAYERS = range(2, 15, 2), range(5, 11)

# These models answer slightly better with a start token, which their tokenizer does not add.
extract.encode = lambda tok, text: [tok.bos_token_id, *tok(text, add_special_tokens=False)["input_ids"]]


def encode(tok, p):
    """None if the name does not start and end on token boundaries."""
    try:
        e = encode_prompt(tok, p)
    except TokenizerPrefixError:
        return None
    return e if e.subj_start >= 1 else None


def generate(model, tok, encoded, **kw):
    kw.setdefault("max_new_tokens", 12)
    return run_greedy(model, tok, encoded, batch_size=64, device=DEVICE, **kw)


def swap(model, tok, encoded, layer, values):
    out = generate(model, tok, encoded, patch=PatchSpec("resid", layer, [e.subj_idx for e in encoded], values.float()))
    assert all(n == 1 for n in out.patch_counts)
    return out.gen_text


def recall(facts, lang):
    """fact number -> entities the model's answer names."""
    file = CACHE / f"recall_{lang}.json"
    if not file.exists():
        model, tok = load(MODELS[lang])
        kept, encoded = [], []
        for i, f in enumerate(facts.facts):
            if any(o in facts.labels[lang][f["r"]] for o in f["valid"]):
                e = encode(tok, prompt(facts.name(f["s"], lang), f["r"], lang))
                if e is not None:
                    kept.append(i)
                    encoded.append(e)
        texts = generate(model, tok, encoded).gen_text
        answers = {str(i): sorted(facts.graders[lang](t, facts.facts[i]["r"])) for i, t in zip(kept, texts)}
        file.parent.mkdir(exist_ok=True)
        file.write_text(json.dumps(answers))
        del model
        free()
    return json.loads(file.read_text())


def name_states(facts, known, lang):
    file = CACHE / f"states_{lang}.pt"
    if not file.exists():
        model, tok = load(MODELS[lang])
        entities = sorted({f["s"] for f in known})
        encoded = []
        for q in entities:
            text = LEAD[lang] + facts.name(q, lang)
            encoded.append(encode_prompt(tok, Prompt(0, text, text, 0, len(LEAD[lang]))))
        layers = sorted({*DONOR_LAYERS, *RECIPIENT_LAYERS})
        out = generate(model, tok, encoded, max_new_tokens=1, record_sites=[("resid", n) for n in layers])
        torch.save(dict(entities=entities, layers={n: out.records[("resid", n, "subj")] for n in layers}), file)
        del model
        free()
    return torch.load(file)


def setup():
    facts = Facts()
    known = facts.known({lang: recall(facts, lang) for lang in MODELS})
    return facts, known, {lang: name_states(facts, known, lang) for lang in MODELS}


def swap_prompts(facts, tok, swaps, lang):
    return [encode(tok, prompt(facts.name(s["recv"], lang), s["r"], lang)) for s in swaps]


def hits(facts, lang, texts, swaps):
    return [s["target"] in facts.graders[lang](t, s["r"]) for t, s in zip(texts, swaps)]


def choose_layers(facts, known, states, donor, recipient, model, tok):
    names = [f["s"] for f in fitting_facts(known)]
    swaps = make_swaps([f for f in known if f["split"] == "val"], 200, f"val{tuple(MODELS)}")
    donors, encoded = [s["donor"] for s in swaps], swap_prompts(facts, tok, swaps, recipient)
    scores = {}
    for a in DONOR_LAYERS:
        for b in RECIPIENT_LAYERS:
            key = fit(to(states[donor], a, names), to(states[recipient], b, names))
            texts = swap(model, tok, encoded, b, key.transform(to(states[donor], a, donors)))
            scores[a, b] = np.mean(hits(facts, recipient, texts, swaps))
    return max(scores, key=lambda ab: (scores[ab], -ab[1], -ab[0]))


def run(facts, known, states, swaps, donor, recipient):
    model, tok = load(MODELS[recipient])
    a, b = choose_layers(facts, known, states, donor, recipient, model, tok)
    rows = fitting_facts(known)
    names, donors = [f["s"] for f in rows], [s["donor"] for s in swaps]
    assert not set(names) & {q for s in swaps for q in (s["donor"], s["recv"])}
    X, Y = to(states[donor], a, names), to(states[recipient], b, names)
    new = to(states[donor], a, donors)

    values = {name: [m.transform(new) for m in maps] for name, maps in fit_all(X, Y, rows).items()}
    values["own_state"] = [to(states[recipient], b, donors)]
    values["average_state"] = [Y.mean(0).expand(len(swaps), -1)]
    by_question = {
        r: sorted({f["s"] for f in known if f["split"] == "train" and f["r"] == r}) for r in {s["r"] for s in swaps}
    }
    average = {r: (to(states[recipient], b, q) if q else Y).mean(0) for r, q in by_question.items()}
    values["average_state_for_question"] = [torch.stack([average[s["r"]] for s in swaps])]
    # The mapped state of another donor, whose answer is different.
    r = rng("wrong", donor, recipient)
    other = []
    for i, s in enumerate(swaps):
        choices = [j for j, t in enumerate(swaps) if t["r"] == s["r"] and t["target"] != s["target"]]
        other.append(r.choice(choices) if choices else (i + 1) % len(swaps))
    values["another_entity"] = [values["key"][0][other]]

    encoded = swap_prompts(facts, tok, swaps, recipient)
    hit = {"no_swap": np.array(hits(facts, recipient, generate(model, tok, encoded).gen_text, swaps), float)}
    for name, draws in values.items():
        hit[name] = np.mean([hits(facts, recipient, swap(model, tok, encoded, b, v), swaps) for v in draws], 0)
    del model
    free()

    group = [facts.entities[s["donor"]]["group"] for s in swaps]  # entities that share a name are resampled together
    in_fit = {(f["r"], f["a"]) for f in known if f["split"] == "train"}
    unseen = np.array([(s["r"], s["target"]) not in in_fit for s in swaps])
    gain = hit["key_shared_answers"] - hit["shuffle_answer"]
    return dict(
        layers=[a, b],
        fitting_names=len(rows),
        accuracy={k: dict(mean=float(v.mean()), ci95=interval(v, group)) for k, v in hit.items()},
        gain_from_matching_the_entity=dict(mean=float(gain.mean()), ci95=interval(gain, group)),
        answer_never_in_fitting=dict(
            swaps=int(unseen.sum()), key=int(hit["key"][unseen].sum()), own_state=int(hit["own_state"][unseen].sum())
        ),
    )


def main():
    facts, known, states = setup()
    swaps = make_swaps([f for f in known if f["split"] == "test"], 1200, f"test{tuple(MODELS)}")
    results = dict(facts=len(facts.facts), known_to_both=len(known), swaps=len(swaps))
    for donor, recipient in (("en", "zh"), ("zh", "en")):
        results[f"{donor}_to_{recipient}"] = r = run(facts, known, states, swaps, donor, recipient)
        print(f"{donor} to {recipient}, layers {r['layers']}")
        for name, v in r["accuracy"].items():
            print(f"  {name:28s} {v['mean']:.1%}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "transfer.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
