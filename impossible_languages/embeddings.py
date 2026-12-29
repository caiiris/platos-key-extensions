"""Table 1, last column: how much of the match is already in the input embeddings, before any layer?

python -m impossible_languages.embeddings
"""

import json

import torch
import torch.nn.functional as F
from platos_key.maps import PlatosKey
from transformers import GPT2LMHeadModel

from .nouns import DONORS, MODELS, RESULTS, forms, load_nouns


def main():
    _, nouns, split = load_nouns()
    fit, test = forms(nouns, split["fit"]), forms(nouns, split["test"])

    def embeddings(name):
        return GPT2LMHeadModel.from_pretrained(MODELS[name]).transformer.wte.weight.detach()

    Y, results = embeddings("gpt2"), {}
    targets = F.normalize(Y[test] - Y[fit].mean(0), dim=1)
    for donor in DONORS:
        X = embeddings(donor)
        mapped = F.normalize(PlatosKey().fit(X[fit], Y[fit]).transform(X[test]) - Y[fit].mean(0), dim=1)
        results[donor] = float(((mapped @ targets.T).argmax(1) == torch.arange(len(test))).float().mean())
        print(f"{donor}: exact noun {results[donor]:.1%}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "embeddings.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
