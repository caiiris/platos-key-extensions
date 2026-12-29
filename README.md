# Relational structure and transfer between language models

Iris Cai, Stanford University

[*Plato's Key*](https://github.com/HazyResearch/platos-key) (Cheng et al., 2026) showed that one language model can answer a question about a person from another model's hidden state, after a rotation, a shift and a single rescaling. This repository has the code and results for my experiments on when that works and what it tells us.

## Results

### Models can learn the same facts and arrange them differently

I trained small transformers from scratch on worlds with the same 256 people, related in different ways. Both the Ladder and Teams models answer every held-out question correctly, but Plato's Key works between Ladder models and barely works between Teams models.

![The same people in two models of each world](figures/five_worlds.png)

*Test people in two models, with the second mapped onto the first. Gap closed is the share of the accuracy lost by hiding a person that the swapped state restores, averaged over six pairs of models.*

One difference is whether the answers say which teams are alike. On Ladder and on a ring, nearby teams give similar answers, and separately trained models tend to agree on which teams are close. On Teams and with random neighbors, they mostly don't.

![How often teams' answers differ, and how far apart a model puts them](figures/distances.png)

*Each cell compares two teams, and lighter means closer. Agreement is the rank correlation between two models' distances between teams.*

The ring keeps its lead over random neighbors up to 8.7M parameters, though the lead shrinks. Ridge regression, which can stretch directions, catches up completely.

![Gap closed by model size](figures/size.png)

### Number and noun identity survive shuffled sentences

Swapping noun states into GPT-2 from the "impossible language" models of [Kallini et al. (2024)](https://arxiv.org/abs/2401.06416):

| Donor's training text | Correct verb | Exact noun |
|---|---:|---:|
| English | 99.0% | 94.9% |
| Reversed | 99.7% | 95.2% |
| WordHop | 98.8% | 89.3% |
| Shuffled | 99.3% | 84.7% |

Word counts from shuffled sentences, with no transformer, find the exact noun 87.1% of the time. Shuffling across the whole corpus brings that down to 0.5%.

### A right answer doesn't mean the right person

Between an English-only and a Chinese-only model, most of the transfer survives when each name is paired with a different one that has the same answer.

![Swaps between English and Chinese models](figures/languages.png)

The same holds across the 30 directions between six English models. Fitting on the wrong people costs about five points if their language and occupation match, but the map no longer finds the right person:

| Paired during fitting | Language | Occupation | Finds the person |
|---|---:|---:|---:|
| Same person | 69.6% | 79.0% | 87.2% |
| Different person, both match | 64.8% | 74.3% | 27.4% |
| Only language matches | 59.3% | 2.3% | 18.0% |
| Only occupation matches | 2.3% | 71.7% | 19.1% |

Much of that is the name itself: the first map finds made-up people 81.0% of the time.

### Replication

I reproduced the published scores for those 30 directions to within 2.4 percentage points ([table](replication/results/replication.csv)).

## Setup

Python 3.10 or later:

```sh
git clone https://github.com/caiiris/platos-key-extensions
cd platos-key-extensions
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

This also installs `platos-key` at the commit I used.

## Reproducing the results

The figures and toy-world statistics come from saved results and take a few seconds:

```sh
python make_figures.py
python -m toy_worlds.statistics
```

To run an experiment from the start:

| Folder | Commands (`python -m ...`) |
|---|---|
| `toy_worlds` | `toy_worlds.run train all`, `toy_worlds.run score all`, `toy_worlds.run export` |
| `impossible_languages` | `impossible_languages.transfer`, `.embeddings`, `.cooccurrence` |
| `chinese_english` | `chinese_english.transfer`, then `.retrieval` |
| `same_person` | `same_person.answers`, `.made_up`, `.two_names` |
| `replication` | `replication.run` |

`toy_worlds.run list` shows every set of models, and `toy_worlds.run train teams ladder` trains just those two. On my Mac, a 2.2M-parameter model takes two to three minutes and an 8.7M one about nine. The last three folders download pretrained models, and a GPU helps.

Each folder's `results/` holds the numbers from my original runs. I tidied the code afterwards and rescored 20 of the 50 toy-world experiments with it, but haven't rerun every experiment from the start. Facts and names come from Wikidata (December 2026), using the entities in [mLAMA](https://github.com/norakassner/mlama) for Chinese and English.

## License

MIT
