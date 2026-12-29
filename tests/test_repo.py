"""Quick checks that need no downloads. Run with `pytest`."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from platos_key.maps import PlatosKey

from chinese_english.facts import Facts, Grader, shuffle_within
from same_person.common import grade, partners
from shared.linalg import svd
from toy_worlds import transfer, worlds
from toy_worlds.experiments import EXPERIMENTS
from toy_worlds.model import DEVICE, Transformer
from toy_worlds.statistics import permutation_test

ROOT = Path(__file__).resolve().parents[1]


def test_svd_rebuilds_the_matrix():
    A = torch.randn(40, 12, dtype=torch.float64)
    U, S, Vh = svd(A)
    assert torch.allclose((U * S) @ Vh, A)


def test_key_recovers_a_rotation():
    Q = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64)).Q
    X = torch.randn(200, 16, dtype=torch.float64) + 3
    Y = 2.5 * (X - X.mean(0)) @ Q - 1
    assert torch.allclose(PlatosKey().fit(X, Y).transform(X).double(), Y, atol=1e-3)


@pytest.mark.parametrize("name", ["ring", "random", "grid2", "grid3", "rewired25", "scattered", "points"])
def test_graphs_are_symmetric_and_hide_the_right_share(name):
    world = worlds.build(name, teams=64)
    assert (world.graph == world.graph.T).all() and world.graph.diagonal().all()
    assert not (world.trained & world.new_teams).any() and not (world.trained & world.new_people).any()
    assert 0.18 < world.new_teams.float().mean() < 0.21


def test_random_neighbors_keep_every_degree():
    assert (worlds.build("random", teams=64).graph.sum(1) == 25).all()


def test_fitting_and_test_people_differ():
    world = worlds.build("teams")
    assert len({*world.fit.tolist(), *world.select.tolist(), *world.test.tolist()}) == worlds.PEOPLE


def test_putting_a_state_back_changes_nothing():
    torch.manual_seed(0)
    model, world = Transformer(worlds.VOCAB, 64).to(DEVICE).eval(), worlds.build("teams")
    Z = transfer.person_states(model)[1]
    tokens = torch.stack([world.test, torch.full_like(world.test, worlds.VS), world.test.flip(0)], 1).to(DEVICE)
    with torch.no_grad():
        assert torch.allclose(model(tokens)[:, -1], model(tokens, Z[world.test].to(DEVICE))[:, -1], atol=1e-4)


def test_grader_takes_the_longest_label():
    labels = {"P17": {"IN": dict(main="印度", alias=[]), "ID": dict(main="印度尼西亚", alias=["印尼"])}}
    assert Grader(labels, "zh")("印度尼西亚。", "P17") == {"ID"}
    labels = {"P17": {"NE": dict(main="Niger", alias=[]), "NG": dict(main="Nigeria", alias=[])}}
    assert Grader(labels, "en")(" Nigeria.", "P17") == {"NG"}


def test_facts_load():
    facts = Facts()
    assert len(facts.facts) == 29611 and all(set(e) >= {"en", "zh", "split"} for e in facts.entities.values())


def test_shuffles_move_everyone_within_their_group():
    keys = [i % 4 for i in range(40)]
    new = shuffle_within(keys, "test")
    assert sorted(new) == list(range(40)) and all(i != j and keys[i] == keys[j] for i, j in enumerate(new))


def test_partners_are_allowed():
    allowed = np.arange(30)[:, None] % 3 == np.arange(30)[None] % 3
    found = partners(allowed, 0)
    assert all(allowed[i, j] and i != j for i, j in enumerate(found))


def test_grade_reads_the_first_answer():
    assert grade("lang", " French, not English") == "French" and grade("job", " an actress") == "actor"


def test_permutation_test():
    assert permutation_test([5, 6, 7, 8, 9], [0, 1, 2, 3, 4]) == pytest.approx(2 / 252)


def test_every_experiment_has_results():
    for name, e in EXPERIMENTS.items():
        saved = json.loads((ROOT / "toy_worlds" / "results" / f"{name}.json").read_text())
        assert len(saved["pairs"]) == len(e.pairs) and len(saved["models"]) == len(e.seeds)
