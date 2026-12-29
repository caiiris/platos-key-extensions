"""Is co-occurrence enough? Map word counts, with no transformer, onto GPT-2's noun states at layer 3.

    python -m impossible_languages.cooccurrence      # needs about 12 GB of memory

Counts come from BabyLM, the text behind the models of Kallini et al., in three versions:
  normal     as written
  sentence   tokens shuffled within each sentence: order is gone, but the same tokens stay together
  corpus     tokens shuffled across the corpus: only token frequencies and sentence lengths are left
Counts within a window become positive pointwise mutual information, then 768 dimensions. The window is chosen
on held-out nouns.
"""

import json
import re

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from platos_key.maps import PlatosKey

from .nouns import CACHE, CONTEXTS, RESULTS, NounModel, forms, load_nouns
from .transfer import all_rows, load_states

DIMENSIONS, LAYER, WINDOWS, VOCAB = 768, 3, (2, 5, 10), 50257
FILES = ("train-00000-of-00002-7e2deb592265ba06", "train-00001-of-00002-cba2012423e26443")


def load_tokens(tok):
    """BabyLM as one array of GPT-2 tokens, and the length of each sentence."""
    file = CACHE / "babylm_tokens.npz"
    if not file.exists():
        text = []
        for name in FILES:
            path = hf_hub_download("deven367/babylm-100M", f"data/{name}.parquet", repo_type="dataset")
            text += pq.read_table(path).column("text").to_pylist()
        sentences = [" " + s.strip() for t in text if t for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
        tokens = []
        for i in range(0, len(sentences), 200_000):
            tokens += [np.array(ids, np.int32) for ids in tok(sentences[i : i + 200_000])["input_ids"]]
        file.parent.mkdir(exist_ok=True)
        np.savez(file, tokens=np.concatenate(tokens), lengths=np.array([len(t) for t in tokens]))
    saved = np.load(file)
    return saved["tokens"], saved["lengths"]


def count(words, sentence, size, near, far):
    """How often word j comes `near` to `far` tokens after word i in the same sentence."""
    counts = np.zeros(size * size, np.float32)
    for gap in range(near, far + 1):
        a, b = words[:-gap], words[gap:]
        ok = (sentence[:-gap] == sentence[gap:]) & (a >= 0) & (b >= 0)
        pairs, n = np.unique(a[ok].astype(np.int64) * size + b[ok], return_counts=True)
        counts[pairs] += n
    return torch.from_numpy(counts.reshape(size, size))


def ppmi(counts):
    rows = counts.sum(1, keepdim=True).clamp(min=1)
    columns = counts.sum(0) ** 0.75
    return (counts / rows / (columns / columns.sum()).clamp(min=1e-12)).log().clamp(min=0)


def reduce(M):
    """The top 768 dimensions, by randomized SVD."""
    g = torch.Generator().manual_seed(0)
    Q = torch.linalg.qr(M @ torch.randn(M.shape[1], DIMENSIONS + 100, generator=g)).Q
    for _ in range(4):
        Q = torch.linalg.qr(M @ (M.T @ Q)).Q
    U, S, _ = torch.linalg.svd(Q.T @ M, full_matrices=False)
    return (Q @ U)[:, :DIMENSIONS] * S[:DIMENSIONS].sqrt()


def main():
    tok, nouns, split = load_nouns()
    states = load_states("gpt2", NounModel("gpt2", tok), nouns)[LAYER]
    tokens, lengths = load_tokens(tok)
    sentence = np.repeat(np.arange(len(lengths)), lengths)

    rng = np.random.default_rng(0)
    texts = {
        "normal": tokens,
        "sentence": tokens[np.lexsort((rng.random(len(tokens)), sentence))],
        "corpus": rng.permutation(tokens),
    }

    # Keep the 24,000 most common tokens and every noun form.
    common = np.argsort(-np.bincount(tokens, minlength=VOCAB))[:24000]
    kept = np.union1d(common, forms(nouns, range(len(nouns))).numpy())
    position = np.full(VOCAB, -1)
    position[kept] = np.arange(len(kept))

    def exact_noun(vectors, part):
        """Share of these noun forms whose mapped vector is closest to the right GPT-2 state."""
        X = vectors[position[forms(nouns, split["fit"])]].repeat_interleave(len(CONTEXTS), 0)
        Y, target = states[all_rows(split["fit"])], states[all_rows(split[part])]
        ids = forms(nouns, split[part])
        mapped = F.normalize(PlatosKey().fit(X, Y).transform(vectors[position[ids]]) - Y.mean(0), dim=1)
        target = target.reshape(len(ids), len(CONTEXTS), -1)
        hits = [
            (mapped @ F.normalize(target[:, k] - Y.mean(0), dim=1).T).argmax(1) == torch.arange(len(ids))
            for k in range(len(CONTEXTS))
        ]
        return float(torch.stack(hits).float().mean())

    results = {}
    for name, text in texts.items():
        words, counts, done, best = position[text], 0, 0, None
        for window in WINDOWS:
            counts = counts + count(words, sentence, len(kept), done + 1, window)
            done = window
            vectors = reduce(ppmi(counts + counts.T))
            score = exact_noun(vectors, "select")
            if best is None or score > best[0]:
                best = score, window, vectors
        results[name] = dict(window=best[1], exact_noun=exact_noun(best[2], "test"))
        print(name, results[name], flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "cooccurrence.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
