"""The nouns, the models and the states shared by the three experiments in this folder."""

import random
from pathlib import Path

import platos_key.extract as extract
import torch
from platos_key.extract import ActivationPatcher, ActivationRecorder, make_batch
from transformers import AutoTokenizer, GPT2LMHeadModel

import shared.linalg  # noqa: F401  (checked SVD)

# platos_key does not know where GPT-2 keeps its layers.
_get_layers = extract.get_decoder_layers
extract.get_decoder_layers = lambda m: m.transformer.h if isinstance(m, GPT2LMHeadModel) else _get_layers(m)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CACHE = HERE / "cache"

# GPT-2 Small models trained by Kallini et al. (2024) on BabyLM, and OpenAI's GPT-2.
MODELS = {
    "gpt2": "gpt2",
    "english": "mission-impossible-lms/no-shuffle-gpt2",
    "full-reverse": "mission-impossible-lms/full-reverse-gpt2",
    "word-hop": "mission-impossible-lms/word-hop-gpt2",
    "shuffled": "mission-impossible-lms/nondeterministic-shuffle-gpt2",
}
DONORS = ("english", "full-reverse", "word-hop", "shuffled")
END, REVERSED = 50256, 50257  # REVERSED marks a reversed sentence in Kallini et al.'s vocabulary

# Words before and after the noun. "The" gives no number away.
CONTEXTS = [
    ("The", " went home."),
    ("But the", " had gone in the morning."),
    ("And the", " came back."),
    ("I think the", " had a lot of money."),
    ("I know that the", " stayed here for a long time."),
]


def noun_pairs(tok):
    """(noun, singular token, plural token) for every noun whose two forms are single GPT-2 tokens."""
    import nltk
    from nltk.corpus import wordnet

    nltk.download("wordnet", quiet=True)
    vocab, out = tok.get_vocab(), []
    for token, i in vocab.items():
        word = token[1:]
        if not (token.startswith("Ġ") and word.isascii() and word.isalpha() and word.islower() and len(word) > 2):
            continue
        senses = wordnet.synsets(word)
        if not senses or senses[0].pos() != "n" or senses[0].lemmas()[0].name().lower() != word:
            continue
        if word[-1] == "y" and word[-2] not in "aeiou":
            plural = word[:-1] + "ies"
        else:
            plural = word + ("es" if word.endswith(("s", "x", "ch", "sh")) else "s")
        if "Ġ" + plural in vocab and wordnet.morphy(plural, "n") == word:
            out.append((word, i, vocab["Ġ" + plural]))
    return sorted(out)


def load_nouns():
    """The tokenizer, the nouns, and the split: 1,231 nouns to fit, 410 to choose layers, 410 to test."""
    tok = AutoTokenizer.from_pretrained("gpt2")
    nouns = noun_pairs(tok)
    order = list(range(len(nouns)))
    random.Random(0).shuffle(order)
    n = len(order) // 5
    return tok, nouns, dict(test=order[:n], select=order[n : 2 * n], fit=order[2 * n :])


def forms(nouns, rows):
    """Token ids of the singular and plural of each noun."""
    return torch.tensor([nouns[i][1 + number] for i in rows for number in (0, 1)])


class NounModel:
    """A GPT-2 that can record or replace its state at a noun."""

    def __init__(self, name, tok, batch=256):
        self.name, self.tok, self.batch = name, tok, batch
        self.model = GPT2LMHeadModel.from_pretrained(MODELS[name], dtype=torch.float32).eval()

    def prompt(self, noun, context):
        """A context ending in the noun, in the word order the model was trained on."""
        before, after = (self.tok(text)["input_ids"] for text in CONTEXTS[context])
        if self.name == "shuffled":
            words = before + after
            random.Random(context).shuffle(words)
            return [END, *words, noun]
        if self.name == "full-reverse":
            return [END, REVERSED, *reversed(after), noun]
        return [END, *before, noun]

    def _run(self, batch):
        return self.model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            position_ids=batch.position_ids,
            logits_to_keep=1,
        ).logits[:, -1]

    @torch.no_grad()
    def states(self, prompts, layers):
        """The state at each prompt's last token, after each of these layers."""
        out = {layer: [] for layer in layers}
        for i in range(0, len(prompts), self.batch):
            b = make_batch(prompts[i : i + self.batch], END, "cpu")
            last = torch.full((len(b.input_ids),), b.seq_len - 1)
            sites = [("resid", layer) for layer in layers]
            with ActivationRecorder(self.model, sites, {"noun": last}, b.seq_len) as recorder:
                self._run(b)
            for layer in layers:
                out[layer].append(recorder.records[("resid", layer, "noun")])
        return {layer: torch.cat(x) for layer, x in out.items()}

    @torch.no_grad()
    def prefers_are(self, prompts, layer=None, states=None):
        """Whether the model prefers " are" to " is" next, optionally with the noun's state replaced."""
        singular, plural = (self.tok(word)["input_ids"][0] for word in (" is", " are"))
        out = []
        for i in range(0, len(prompts), self.batch):
            b = make_batch(prompts[i : i + self.batch], END, "cpu")
            if states is None:
                logits = self._run(b)
            else:
                last = torch.full((len(b.input_ids),), b.seq_len - 1)
                values = states[i : i + self.batch].float()
                with ActivationPatcher(self.model, "resid", layer, last, values, b.seq_len) as patcher:
                    logits = self._run(b)
                assert patcher.n_applied == 1
            out.append(logits[:, plural] > logits[:, singular])
        return torch.cat(out)
