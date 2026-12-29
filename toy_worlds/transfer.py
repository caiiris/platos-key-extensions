"""Fit maps between two models of the same world, swap states and compare how the models arrange the people."""

import numpy as np
import torch
import torch.nn.functional as F
from platos_key.maps import PlatosKey
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from shared.linalg import svd

from .model import DEVICE
from .worlds import CITIES, PEOPLE

RANKS = (8, 32, None)  # None keeps every direction
PENALTIES = (1e-3, 1e-1)
MORE_PENALTIES = (0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def mean(values):
    return float(np.mean(values))


# ---------- asking a model ----------


def balanced_accuracy(guess, answer, n_answers):
    """Accuracy with every answer weighted equally."""
    return mean([(guess[answer == k] == k).double().mean() for k in range(n_answers)])


@torch.no_grad()
def ask(model, question, a, b, swap=None, batch=20000):
    """Accuracy on `a vs b`, with a's state replaced by `swap` if it is given."""
    guesses = []
    for i in range(0, len(a), batch):
        tokens = torch.stack([a[i : i + batch], torch.full_like(a[i : i + batch], question.word), b[i : i + batch]], 1)
        states = None if swap is None else swap[i : i + batch].to(DEVICE)
        logits = model(tokens.to(DEVICE), states)[:, -1]
        choices = logits[:, question.first_answer : question.first_answer + question.n_answers]
        guesses.append(choices.argmax(1).cpu())
    return balanced_accuracy(torch.cat(guesses), question.answers[a, b], question.n_answers)


def accuracy(model, world, pairs, question=0):
    """Accuracy on a set of pairs, given as a people x people mask. None if the set is empty."""
    if not pairs.any():
        return None
    return ask(model, world.questions[question], *pairs.nonzero(as_tuple=True))


def swap_accuracy(model, world, people, states):
    """Accuracy when each of these people is replaced by a state, against every opponent they can meet."""
    a = people.repeat_interleave(PEOPLE)
    b = torch.arange(PEOPLE).repeat(len(people))
    ok = world.allowed[a, b]
    swap = states.float().repeat_interleave(PEOPLE, 0)[ok]
    return ask(model, world.questions[0], a[ok], b[ok], swap)


def opponent_only(world):
    """The best accuracy possible from the opponent alone."""
    q = world.questions[0]
    counts = torch.stack([(q.answers == k) & world.allowed for k in range(q.n_answers)]).float()
    share = counts / counts.sum((1, 2), keepdim=True)
    return float(share.sum(1).max(0).values.sum() / q.n_answers)


def person_states(model):
    return model.states(torch.arange(PEOPLE, device=DEVICE)[:, None])


# ---------- maps ----------


def fit_key(X, Y, rank=None):
    """Plato's Key, optionally between the top principal components of each side."""
    if rank is None:
        return PlatosKey().fit(X, Y).transform
    X, Y = X.double(), Y.double()
    mean_x, mean_y = X.mean(0), Y.mean(0)
    P, Q = (svd(Z)[2][:rank].T for Z in (X - mean_x, Y - mean_y))
    key = PlatosKey().fit((X - mean_x) @ P, (Y - mean_y) @ Q)
    return lambda Z: mean_y + key.transform((Z.double() - mean_x) @ P).double() @ Q.T


def fit_ridge(X, Y, penalty):
    """Ridge regression. The penalty is relative to the average variance of a direction."""
    X, Y = X.double(), Y.double()
    mean_x, mean_y = X.mean(0), Y.mean(0)
    U, S, Vh = svd(X - mean_x)
    keep = S > S[0] * 1e-10
    U, S, Vh = U[:, keep], S[keep], Vh[keep]
    shrink = S / (S**2 + penalty * (S**2).sum() / X.shape[1])
    W = Vh.T @ (shrink[:, None] * (U.T @ (Y - mean_y)))
    return lambda Z: mean_y + (Z.double() - mean_x) @ W


def gap_closed(world, donor, recipient, model, fit, options):
    """Share of the accuracy lost by hiding the first person that a swap restores.

    donor: the donor's states at each layer. recipient: the recipient's states after its first block.
    The donor layer and the map's setting are chosen on 30 people and scored on 56 others.
    """
    floor = opponent_only(world)
    own = swap_accuracy(model, world, world.test, recipient[world.test])
    best = None
    for states in donor:
        for option in options:
            f = fit(states[world.fit], recipient[world.fit], option)
            score = swap_accuracy(model, world, world.select, f(states[world.select]))
            if best is None or score > best[0]:
                best = score, f, states
    _, f, states = best
    return (swap_accuracy(model, world, world.test, f(states[world.test])) - floor) / (own - floor)


# ---------- geometry ----------


def remove_city(world, Z):
    """States centered, with the average of each city removed."""
    C = F.one_hot(world.city, CITIES).double()
    X = Z.double() - Z.double().mean(0)
    return X - C @ torch.linalg.lstsq(C, X).solution


def team_centers(world, Z):
    """The average state of each team."""
    return torch.stack([Z[world.team == t].double().mean(0) for t in range(world.n_teams)])


def directions(Z):
    """How many directions the states vary along (participation ratio)."""
    v = svd(Z)[1] ** 2
    return float(v.sum() ** 2 / (v**2).sum())


def variance_explained(world, X, Y):
    """R^2 for the test people of a scaled rotation fitted on other people, with city averages removed."""
    X, Y = remove_city(world, X), remove_city(world, Y)
    U, S, Vh = svd(X[world.fit].T @ Y[world.fit])
    scale = S.sum() / (X[world.fit] ** 2).sum()
    guess, actual = scale * X[world.test] @ (U @ Vh), Y[world.test]
    return float(1 - ((guess - actual) ** 2).sum() / ((actual - actual.mean(0)) ** 2).sum())


def distance_agreement(A, B):
    """Rank correlation between two models' distances between teams."""
    return float(spearmanr(pdist(A.numpy()), pdist(B.numpy())).statistic)


def rotation_fit(A, B, shuffles=200):
    """Share of the variation in B's team centers explained by the best rotation of A's: right names, then shuffled."""

    def root(X):
        X = (X - X.mean(0)).numpy()
        values, vectors = np.linalg.eigh(X @ X.T)
        values = values.clip(0)
        return (vectors * values**0.5) @ vectors.T, values.sum()

    (P, a), (Q, b) = root(A), root(B)

    def fit(names):
        return np.linalg.svd(P[np.ix_(names, names)] @ Q, compute_uv=False).sum() ** 2 / (a * b)

    rng = np.random.default_rng(0)
    return float(fit(np.arange(len(A)))), mean([fit(rng.permutation(len(A))) for _ in range(shuffles)])


def branch_spread(world, Z):
    """Tree only. How uneven the distances between sibling branches are: standard deviation over mean."""
    centers = team_centers(world, remove_city(world, Z))
    siblings = [pdist(centers[i : i + 4].numpy()) for i in range(0, len(centers), 4)]
    return mean([d.std() / d.mean() for d in siblings])


def shuffle_teams(world, donor, g):
    """Give every team the states of another team. People keep their own city and their place within the team."""
    new_team = torch.randperm(world.n_teams, generator=g)
    person_at = {(t, s): i for i, (t, s) in enumerate(zip(world.team.tolist(), world.slot.tolist()))}
    source = torch.tensor([person_at[int(new_team[t]), s] for t, s in zip(world.team.tolist(), world.slot.tolist())])
    shuffled = []
    for Z in donor:
        rest = remove_city(world, Z)
        shuffled.append(Z.double() - rest + rest[source])
    return shuffled


# ---------- everything for one pair ----------


def describe(world, model):
    """What one model learned."""
    Z = person_states(model)[1]
    return dict(
        trained=accuracy(model, world, world.trained),
        new_people=accuracy(model, world, world.new_people),
        new_teams=accuracy(model, world, world.new_teams),
        own=swap_accuracy(model, world, world.test, Z[world.test]),
        directions=directions(remove_city(world, Z)),
    )


def compare(world, models, ranks=RANKS, penalties=PENALTIES, shuffled_teams=0, seed=100):
    """Every measure for one pair of models. Swaps are averaged over the two directions."""
    Z = [person_states(m) for m in models]
    both = ((0, 1), (1, 0))
    fits = {"key": (fit_key, ranks), "ridge": (fit_ridge, penalties)}
    if ranks == RANKS:
        fits["key_full_rank"] = (fit_key, (None,))

    out = {
        name: mean([gap_closed(world, Z[d], Z[r][1], models[r], fit, options) for d, r in both])
        for name, (fit, options) in fits.items()
    }
    if shuffled_teams:
        for name in ("key", "ridge"):
            g = torch.Generator().manual_seed(seed)
            out[f"{name}_shuffled_teams"] = mean(
                [
                    gap_closed(world, shuffle_teams(world, Z[d], g), Z[r][1], models[r], *fits[name])
                    for d, r in both
                    for _ in range(shuffled_teams)
                ]
            )
    out["variance_explained"] = mean([variance_explained(world, Z[d][1], Z[r][1]) for d, r in both])
    centers = [team_centers(world, z[1]) for z in Z]
    out["agreement"] = distance_agreement(*centers)
    out["rotation_fit"], out["rotation_fit_shuffled"] = rotation_fit(*centers)
    return out
