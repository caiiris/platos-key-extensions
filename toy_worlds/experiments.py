"""Every set of models in the note: which world, what size, which seeds."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

from . import worlds
from .transfer import MORE_PENALTIES, PENALTIES, RANKS

ACCURATE = 0.99


@dataclass(frozen=True)
class Experiment:
    world: str
    seeds: tuple  # one (initial weights, batches) pair of seeds per model
    pairs: tuple  # which models are compared
    width: int = 64
    learning_rate: float = 2e-3
    teams: int = 16
    hide: float = 0.2
    world_seeds: tuple = None  # one per pair of models, for worlds with a graph
    facts: str = None  # "different" or "same": 64 facts per team, or 64 phrasings of one
    retry: bool = False  # train again with new seeds if accuracy on new pairs of people is under 99%
    ranks: tuple = RANKS
    penalties: tuple = PENALTIES
    shuffled_teams: int = 0  # how many times to shuffle the donor's teams

    @lru_cache(maxsize=None)
    def build(self, model):
        """The world a model is trained on."""
        seed = self.world_seeds[model // 2] if self.world_seeds else worlds.DEFAULT_SEED
        facts = None if self.facts is None else worlds.team_facts(self.facts == "different")
        return worlds.build(self.world, self.teams, self.hide, seed, facts)


def side_by_side(models):
    return tuple((i, i + 1) for i in range(0, models, 2))


def two_seeds(first, models):
    return tuple((first + 2 * i, first + 2 * i + 1) for i in range(models))


def same_seed(first, models):
    return tuple((first + i, first + i) for i in range(models))


EXPERIMENTS = {}

# The five worlds (Figure 1), 12 models each.
for i, name in enumerate(("line", "ladder", "sphere", "tree", "teams")):
    EXPERIMENTS[name] = Experiment(name, two_seeds(10000 + 24 * i, 12), side_by_side(12))

# The same worlds with 2.2M parameters, three models each.
for name in ("line", "ladder", "sphere", "tree", "teams"):
    EXPERIMENTS[f"{name}_w256"] = Experiment(name, same_seed(0, 3), tuple(combinations(range(3), 2)), width=256)

# Pairs of Teams models that differ only in their initial weights.
EXPERIMENTS["teams_same_batches"] = Experiment(
    "teams", tuple((10152 + 2 * i, 10153 + 2 * (i // 2 * 2)) for i in range(6)), side_by_side(6)
)

# Table 2: 64 facts per team, or 64 phrasings of one fact.
EXPERIMENTS["teams_64_facts"] = Experiment(
    "teams", two_seeds(10180, 10), side_by_side(10), facts="different", penalties=MORE_PENALTIES, shuffled_teams=3
)
EXPERIMENTS["teams_64_phrasings"] = Experiment(
    "teams", two_seeds(10200, 10), side_by_side(10), facts="same", penalties=MORE_PENALTIES
)

# The 16-team ring with a membership question, and its control. Only the full-rank map was used here.
EXPERIMENTS["ring_and_membership"] = Experiment(
    "ring_and_membership", same_seed(1000, 4), tuple(combinations(range(4), 2)), ranks=(None,)
)
EXPERIMENTS["membership_twice"] = Experiment(
    "membership_twice", same_seed(3000, 4), tuple(combinations(range(4), 2)), ranks=(None,)
)

# The first 64-team models, trained at the higher learning rate (Figure 3 and the shuffled-team check).
for name, seed in (("ring", 20000), ("random", 21000)):
    EXPERIMENTS[f"{name}_first"] = Experiment(
        name, two_seeds(seed, 10), side_by_side(10), teams=64, penalties=MORE_PENALTIES, shuffled_teams=3
    )
EXPERIMENTS["ring_nothing_hidden"] = Experiment(
    "ring", two_seeds(72000, 10), side_by_side(10), teams=64, hide=0.0, retry=True
)


def neighbor_worlds(name, world, width, first_seed, teams=64, world_seeds=(31,) * 5, hide=0.2):
    models = 2 * len(world_seeds)
    EXPERIMENTS[name] = Experiment(
        world,
        two_seeds(first_seed, models),
        side_by_side(models),
        width=width,
        learning_rate=1e-3,
        teams=teams,
        hide=hide,
        world_seeds=world_seeds,
        retry=True,
    )


# Table 4: the ring against random neighbors at five sizes.
for i, width in enumerate((64, 128, 256, 512)):
    neighbor_worlds(f"ring_w{width}", "ring", width, 60000 + 2000 * i)
    neighbor_worlds(f"random_w{width}", "random", width, 61000 + 2000 * i)
neighbor_worlds("ring_w384", "ring", 384, 120000)
neighbor_worlds("random_w384", "random", 384, 121000)

# Grids at four sizes.
for i, width in enumerate((64, 128, 256, 512)):
    neighbor_worlds(f"grid2_w{width}", "grid2", width, 112000 + 2000 * i)
    neighbor_worlds(f"grid3_w{width}", "grid3", width, 113000 + 2000 * i)

# From here on, every pair of models has its own graph and hidden pairs.
NEW = (41, 42, 43, 44, 45)
neighbor_worlds("ring_new_w512", "ring", 512, 110000, world_seeds=NEW[:4])
neighbor_worlds("random_new_w512", "random", 512, 111000, world_seeds=NEW[:4])

# Fewer teams.
neighbor_worlds("ring_16_teams", "ring", 64, 100000, teams=16, world_seeds=NEW)
neighbor_worlds("random_16_teams", "random", 64, 101000, teams=16, world_seeds=NEW)
neighbor_worlds("ring_32_teams", "ring", 64, 102000, teams=32, world_seeds=NEW)
neighbor_worlds("random_32_teams", "random", 64, 103000, teams=32, world_seeds=NEW)
neighbor_worlds("ring_16_teams_nothing_hidden", "ring", 64, 104000, teams=16, world_seeds=NEW, hide=0.0)

# Breaking the ring by moving some of its links, and two other ways to choose neighbors.
neighbor_worlds("ring_new", "ring", 64, 105000, world_seeds=NEW)
neighbor_worlds("rewired10", "rewired10", 64, 106000, world_seeds=NEW)
neighbor_worlds("rewired25", "rewired25", 64, 107000, world_seeds=NEW)
neighbor_worlds("rewired50", "rewired50", 64, 108000, world_seeds=NEW)
neighbor_worlds("random_new", "random", 64, 109000, world_seeds=NEW)
neighbor_worlds("scattered", "scattered", 64, 300000, world_seeds=NEW)
neighbor_worlds("points", "points", 64, 301000, world_seeds=NEW)
