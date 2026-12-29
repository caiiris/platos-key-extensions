"""The toy worlds. Each has the same 256 people and cities. Only the relation between people changes.

line       256 distinct ranks              A vs B: does A rank above or below B?
ladder     16 ranked teams of 16           A vs B: does A's team outrank B's? Teammates are never compared.
sphere     random unit vectors in 8D       A vs B: is this pair among the closest 25%?
teams      16 unranked teams of 16         A vs B: are they teammates?
tree       leaves of a 4-way tree          A vs B: how many steps from the root do they share (0 to 3)?

ring       teams on a ring                 A vs B: are their teams near each other?
random     same number of neighbors, chosen at random
grid2      teams on an 8 x 8 grid with wrapped edges
grid3      teams on a 4 x 4 x 4 grid with wrapped edges
rewired10  a ring with 10% of its links moved (also rewired25, rewired50)
scattered  every team has the same irregular pattern of neighbors around the ring
points     teams are random points on a sphere, and the closest pairs are neighbors

ring_and_membership   the 16-team ring, plus the teams question
membership_twice      the teams question asked in two ways
"""

from dataclasses import dataclass, field

import numpy as np
import torch

PEOPLE, CITIES = 256, 10

# Tokens 0-255 are people. The rest are the two linking words, the answers and the cities.
VS, IN = 256, 257
HIGHER_LOWER, SHARED_STEPS, YES_NO, CITY = 258, 260, 264, 266
VOCAB = CITY + CITIES

DEFAULT_SEED = 31


@dataclass
class Question:
    word: int  # the token between A and B
    first_answer: int  # the token for answer 0
    answers: torch.Tensor  # answers[a, b], from 0 to n_answers - 1

    @property
    def n_answers(self):
        return int(self.answers.max()) + 1


@dataclass
class World:
    questions: list  # swaps are scored on the first one
    city: torch.Tensor
    team: torch.Tensor  # each person's team (for line and sphere, blocks of 16 in the hidden order)
    allowed: torch.Tensor  # pairs that have an answer
    trained: torch.Tensor  # pairs shown in training
    new_people: torch.Tensor  # held-out pairs of people whose teams were compared
    new_teams: torch.Tensor  # every pair of people from two teams that were never compared
    fit: torch.Tensor  # 170 people to fit maps on
    select: torch.Tensor  # 30 people to choose the donor layer and rank
    test: torch.Tensor  # 56 people to score
    slot: torch.Tensor = None  # each person's place within their team
    graph: torch.Tensor = None  # teams x teams, True for neighbors
    facts: torch.Tensor = field(default=None)  # facts x teams, for the yes-or-no questions about a team
    vocab: int = VOCAB

    @property
    def n_teams(self):
        return int(self.team.max()) + 1


def build(name, teams=16, hide=0.2, seed=DEFAULT_SEED, facts=None):
    """Make a world. `hide` is the share of team pairs never compared; `seed` sets the graph and the hidden pairs."""
    g = torch.Generator().manual_seed(0)
    order = torch.randperm(PEOPLE, generator=g)
    city = torch.randint(CITIES, (PEOPLE,), generator=g)
    for _ in range(2):  # these draws belonged to two worlds we no longer use; removing them would change the rest
        torch.randperm(PEOPLE, generator=g)
    held_out = torch.triu(torch.rand(PEOPLE, PEOPLE, generator=g) < 0.2, 1)
    held_out = held_out | held_out.T
    people = torch.randperm(PEOPLE, generator=g)

    different = ~torch.eye(PEOPLE, dtype=torch.bool)
    allowed, hidden = different, torch.zeros_like(different)
    size = PEOPLE // teams
    team, graph, vocab = order // size, None, VOCAB
    a, b = order[:, None], order[None]
    same_team = Question(VS, YES_NO, (team[:, None] == team[None]).long())

    if name == "line":
        questions = [Question(VS, HIGHER_LOWER, (a > b).long())]
    elif name == "ladder":
        questions = [Question(VS, HIGHER_LOWER, (team[:, None] > team[None]).long())]
        allowed = team[:, None] != team[None]
    elif name == "sphere":
        x = torch.randn(PEOPLE, 8, generator=torch.Generator().manual_seed(11))
        x = x / x.norm(dim=1, keepdim=True)
        closeness = x @ x.T
        questions = [Question(VS, YES_NO, (closeness > closeness[different].quantile(0.75)).long())]
    elif name == "teams":
        questions = [same_team]
    elif name == "tree":
        shared = sum((a // branch == b // branch).long() for branch in (64, 16, 4))
        questions = [Question(VS, SHARED_STEPS, shared)]
    elif name in ("ring_and_membership", "membership_twice"):
        graph = (
            neighbors("ring", teams, seed)[0] if name == "ring_and_membership" else torch.eye(teams, dtype=torch.bool)
        )
        questions = [same_team, Question(VOCAB, VOCAB + 1, graph[team][:, team].long())]
        vocab = VOCAB + 3
    else:
        graph, g = neighbors(name, teams, seed)
        questions = [Question(VS, YES_NO, graph[team][:, team].long())]
        hidden = hide_team_pairs(graph, hide, g)[team][:, team]

    if facts is not None:
        vocab = VOCAB + len(facts) + 2
    return World(
        questions=questions,
        city=city,
        team=team,
        slot=order % size,
        allowed=allowed,
        trained=allowed & ~held_out & ~hidden,
        new_people=allowed & held_out & ~hidden,
        new_teams=allowed & hidden,
        fit=people[:170],
        select=people[170:200],
        test=people[200:],
        graph=graph,
        facts=facts,
        vocab=vocab,
    )


def team_facts(different):
    """64 yes-or-no questions per team, each true of half the teams; or one of them phrased in 64 ways."""
    g = torch.Generator().manual_seed(21)
    facts = torch.stack([(torch.randperm(16, generator=g) < 8).long() for _ in range(64)])
    return facts if different else facts[:1].repeat(64, 1)


def ring_distance(teams):
    i = torch.arange(teams)
    d = (i[:, None] - i[None]).abs()
    return torch.minimum(d, teams - d)


def grid_distance(teams, side, dims):
    i = torch.arange(teams)
    steps = []
    for axis in range(dims):
        x = i // side**axis % side
        d = (x[:, None] - x[None]).abs()
        steps.append(torch.minimum(d, side - d))
    return torch.stack(steps).max(0).values


def neighbors(name, teams, seed):
    """Which teams are near each other. Returns the graph (each team is near itself) and the random generator."""
    g = torch.Generator().manual_seed(seed)
    reach = 3 * teams // 16  # neighbors on each side of the ring
    itself = torch.eye(teams, dtype=torch.bool)
    ring = ring_distance(teams) <= reach
    if name == "ring":
        return ring, g
    if name == "random":
        return swap_links(ring & ~itself, 400 * teams, g) | itself, g
    if name == "grid2":
        return grid_distance(teams, 8, 2) <= 2, g
    if name == "grid3":
        return grid_distance(teams, 4, 3) <= 1, g
    if name.startswith("rewired"):
        return rewire(ring & ~itself, int(name[7:]), seed) | itself, g
    if name == "scattered":
        steps = np.random.default_rng([seed, 1]).choice(np.arange(1, teams // 2), reach, replace=False)
        return torch.isin(ring_distance(teams), torch.tensor(steps)) | itself, g
    if name == "points":
        x = np.random.default_rng([seed, 2]).normal(size=(teams, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        closeness = x @ x.T
        cutoff = np.sort(closeness[np.triu_indices(teams, 1)])[-teams * reach]
        return torch.from_numpy(closeness >= cutoff) | itself, g
    raise ValueError(f"unknown world: {name}")


def swap_links(links, attempts, g):
    """Trade the ends of random pairs of links. Every team keeps its number of neighbors."""
    links = links.clone()
    for _ in range(attempts):
        edges = torch.triu(links).nonzero()
        (p, q), (s, t) = edges[torch.randint(len(edges), (2,), generator=g)].tolist()
        if torch.rand(1, generator=g) < 0.5:
            s, t = t, s
        if len({p, q, s, t}) == 4 and not links[p, t] and not links[s, q]:
            links[p, q] = links[q, p] = links[s, t] = links[t, s] = False
            links[p, t] = links[t, p] = links[s, q] = links[q, s] = True
    return links


def rewire(ring, percent, seed):
    """Trade link ends until this percentage of the links are no longer links of the ring."""
    rng = np.random.default_rng([seed, percent])
    ring = ring.numpy()
    links = ring.copy()
    edges = np.argwhere(np.triu(links))
    while (~ring[edges[:, 0], edges[:, 1]]).mean() < percent / 100:
        i, j = rng.integers(len(edges), size=2)
        (p, q), (s, t) = edges[i], edges[j] if rng.random() < 0.5 else edges[j][::-1]
        if len({p, q, s, t}) == 4 and not links[p, t] and not links[s, q]:
            links[p, q] = links[q, p] = links[s, t] = links[t, s] = False
            links[p, t] = links[t, p] = links[s, q] = links[q, s] = True
            edges[i], edges[j] = (p, t), (s, q)
    return torch.from_numpy(links)


def hide_team_pairs(graph, share, g):
    """Hide the same share of near and far team pairs."""
    hidden = torch.zeros_like(graph)
    different = ~torch.eye(len(graph), dtype=torch.bool)
    for near in (True, False):
        pairs = torch.triu((graph == near) & different).nonzero()
        pairs = pairs[torch.randperm(len(pairs), generator=g)[: round(share * len(pairs))]]
        hidden[pairs[:, 0], pairs[:, 1]] = hidden[pairs[:, 1], pairs[:, 0]] = True
    return hidden
