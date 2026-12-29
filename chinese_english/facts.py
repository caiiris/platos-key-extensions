"""The facts, how they are asked and graded, and which entities are swapped."""

import gzip
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from platos_key.data import ModelSpec, Prompt
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
DATA, CACHE, RESULTS = HERE / "data" / "facts.json.gz", HERE / "cache", HERE / "results"

MODELS = {
    "en": ModelSpec("hplt-en", "HPLT/hplt2c_eng_checkpoints", "llama", "HPLT v2 English", 24,
                    revision="34ee53841a7d38ac46d386e57957d217b108b8fd"),
    "zh": ModelSpec("hplt-zh", "HPLT/hplt2c_zhos_checkpoints", "llama", "HPLT v2 Chinese", 24,
                    revision="763e8899c186e90306e3088b310db0e8edb060f1"),
}  # fmt: skip

# The name comes first, so the state at its last token cannot contain the question. The Chinese quotation marks
# keep the tokenizer from merging the name with the next character.
LEAD = {"en": "Fact: ", "zh": "事实：「"}
RELATIONS = {
    "P17": ("country", " is located in the country of", "」所在的国家是"),
    "P19": ("birthplace", " was born in the city of", "」的出生地是"),
    "P20": ("place of death", " died in the city of", "」的逝世地是"),
    "P27": ("citizenship", " is a citizen of", "」的国籍是"),
    "P30": ("continent", " is located on the continent of", "」所在的大洲是"),
    "P36": ("capital", "'s capital is the city of", "」的首都是"),
    "P37": ("official language", "'s official language is", "」的官方语言是"),
    "P38": ("currency", "'s currency is the", "」的货币是"),
    "P50": ("author", " was written by the author", "」的作者是"),
    "P57": ("director", " was directed by", "」的导演是"),
    "P101": ("field of work", "'s field of work is", "」的研究领域是"),
    "P103": ("native language", "'s native language is", "」的母语是"),
    "P106": ("occupation", "'s occupation is", "」的职业是"),
    "P112": ("founder", " was founded by", "」的创始人是"),
    "P136": ("genre", "'s genre is", "」的流派是"),
    "P140": ("religion", "'s religion is", "」的宗教信仰是"),
    "P159": ("headquarters", " is headquartered in the city of", "」的总部位于"),
    "P176": ("manufacturer", " is manufactured by the company", "」的制造商是"),
    "P178": ("developer", " was developed by the company", "」的开发商是"),
    "P364": ("original language", "'s original language is", "」的原始语言是"),
    "P413": ("sports position", " plays in the position of", "」在场上的位置是"),
    "P449": ("TV network", " originally aired on the network", "」的首播频道是"),
    "P495": ("country of origin", "'s country of origin is", "」的原产国是"),
    "P641": ("sport", "'s sport is", "」从事的运动是"),
    "P1303": ("instrument", " plays the instrument called the", "」演奏的乐器是"),
}


def rng(*parts):
    return random.Random(":".join(map(str, (0, *parts))))


def prompt(name, relation, lang):
    before = LEAD[lang] + name
    return Prompt(0, before + RELATIONS[relation][1 if lang == "en" else 2], before, 0, len(LEAD[lang]))


def normalize(text, lang):
    text = unicodedata.normalize("NFKC", text).strip(" \t\u3000\"'“”‘’《》「」『』〈〉【】:：")
    if lang == "en":
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
        text = re.sub(r"^(the|a|an) ", "", re.sub(r"\s+", " ", text.casefold()))
    return text


class Grader:
    """Which entities a completion names, by the longest known label it starts with. Taking the longest keeps
    印度尼西亚 (Indonesia) from being read as 印度 (India)."""

    def __init__(self, labels, lang):
        self.lang, self.table = lang, {}
        for relation, entities in labels.items():
            main, alias = defaultdict(set), defaultdict(set)
            for q, label in entities.items():
                main[normalize(label["main"], lang)].add(q)
                for a in label["alias"]:
                    if len(a := normalize(a, lang)) >= 2:
                        alias[a].add(q)
            # A main label beats another entity's alias.
            self.table[relation] = {k: v for k, v in {**alias, **main}.items() if k}
        self.longest = {r: max(map(len, t), default=0) for r, t in self.table.items()}

    def __call__(self, text, relation):
        text = normalize(text.split("\n")[0], self.lang)
        for n in range(min(len(text), self.longest.get(relation, 0)), 0, -1):
            whole_word = self.lang == "zh" or not text[n : n + 1].isalnum()
            if text[:n] in self.table[relation] and whole_word:
                return self.table[relation][text[:n]]
        return set()


class Facts:
    def __init__(self):
        saved = json.loads(gzip.decompress(DATA.read_bytes()))
        self.entities, self.facts, self.labels = saved["subjects"], saved["facts"], saved["labels"]
        self.graders = {lang: Grader(self.labels[lang], lang) for lang in MODELS}

    def name(self, entity, lang):
        return self.entities[entity][lang]

    def known(self, answers):
        """Facts both models get right in their own language, with the same single answer."""
        out = []
        for i, fact in enumerate(self.facts):
            shared = set(fact["valid"])
            for lang in MODELS:
                shared &= set(answers[lang].get(str(i), []))
            if len(shared) == 1:
                split = self.entities[fact["s"]]["split"]
                out.append({**fact, "a": shared.pop(), "split": split})
        return out


def make_swaps(facts, n, tag):
    """Pairs of entities asked the same question. Each entity gives and receives at most once, and neither
    one's answer is true of the other."""
    r, by_relation = rng("swaps", tag), defaultdict(list)
    for f in facts:
        by_relation[f["r"]].append(f)
    used, swaps = set(), []
    for relation in sorted(by_relation, key=lambda k: (len(by_relation[k]), k)):  # rare questions choose first
        pool = [f for f in by_relation[relation] if f["s"] not in used]
        r.shuffle(pool)
        per_answer, chosen = defaultdict(int), []
        for f in pool:
            if len(chosen) < 120 and per_answer[f["a"]] < 15:
                per_answer[f["a"]] += 1
                chosen.append(f)
        if len(chosen) < 2:
            continue
        cost = np.random.default_rng(r.getrandbits(32)).random((len(chosen), len(chosen)))
        for i, d in enumerate(chosen):
            for j, e in enumerate(chosen):
                if d["s"] == e["s"] or d["a"] in e["valid"] or e["a"] in d["valid"]:
                    cost[i, j] = 1e6
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 1e6:
                donor, recipient = chosen[i], chosen[j]
                swaps.append({"r": relation, "donor": donor["s"], "recv": recipient["s"],
                              "target": donor["a"], "recv_answer": recipient["a"]})  # fmt: skip
                used |= {donor["s"], recipient["s"]}
    r.shuffle(swaps)
    return swaps[:n]


def shuffle_within(keys, tag):
    """A permutation that moves every item to another with the same key, where there is one."""
    r, out, groups = rng("derange", tag), list(range(len(keys))), defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    for k in sorted(groups, key=str):
        g = groups[k]
        r.shuffle(g)
        for a, b in zip(g, g[1:] + g[:1]):
            out[a] = b
    return out
