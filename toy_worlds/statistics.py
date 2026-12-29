"""Table 4 and the tests that go with it, from the saved results.

python -m toy_worlds.statistics
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
WIDTHS = (64, 128, 256, 384, 512)


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def pairs(name, measure="key"):
    return np.array([p[measure] for p in load(name)["pairs"]])


def permutation_test(a, b):
    """Exact two-sided test for a difference in means, over every way to split the pairs into two groups."""
    x, observed = np.concatenate([a, b]), abs(np.mean(a) - np.mean(b))
    count = total = 0
    for chosen in combinations(range(len(x)), len(a)):
        rest = np.delete(x, chosen)
        count += abs(x[list(chosen)].mean() - rest.mean()) >= observed - 1e-12
        total += 1
    return count / total


def holm(p_values):
    """Holm's correction for several tests."""
    order, out, worst = np.argsort(p_values), np.empty(len(p_values)), 0
    for rank, i in enumerate(order):
        worst = max(worst, min(1, (len(order) - rank) * p_values[i]))
        out[i] = worst
    return out.tolist()


def trend_test(widths, draws=100_000):
    """Does the ring's lead change with size? Slope of the lead per doubling of width, with widths shuffled
    among the pairs of each world."""
    rng = np.random.default_rng(0)
    observed, shuffled = 0, 0
    for world, sign in (("ring", 1), ("random", -1)):
        y = np.concatenate([pairs(f"{world}_w{w}") for w in widths])
        x = np.log2(np.repeat(widths, [len(pairs(f"{world}_w{w}")) for w in widths]))
        x, y = x - x.mean(), y - y.mean()
        observed += sign * (x @ y) / (x @ x)
        shuffled = shuffled + sign * (rng.permuted(np.tile(x, (draws, 1)), axis=1) @ y) / (x @ x)
    return observed, (1 + (np.abs(shuffled) >= abs(observed) - 1e-12).sum()) / (draws + 1)


def main():
    print("Table 4         hidden pairs   agreement     Plato's Key    ridge         p")
    for w in WIDTHS:
        names = [f"ring_w{w}", f"random_w{w}"]
        hidden = [np.mean([m["new_teams"] for m in load(n)["models"]]) for n in names]
        columns = [f"{100 * h:3.0f}" for h in hidden]
        columns += [f"{pairs(n, 'agreement').mean():.2f}" for n in names]
        columns += [f"{100 * pairs(n, k).mean():3.0f}" for k in ("key", "ridge") for n in names]
        size = f"{load(names[0])['parameters'] / 1e6:.2f}M"
        print(f"{size:>8}  " + "  ".join(f"{c:>5}" for c in columns), f"  {permutation_test(*map(pairs, names)):.3f}")

    print("\nChange in the ring's lead per doubling of width")
    for widths in (WIDTHS, WIDTHS[:-1]):
        slope, p = trend_test(widths)
        print(f"  widths {widths}: {100 * slope:+.1f} points, p = {p:.3f}")

    print("\nOther comparisons")
    for a, b in (
        ("ring_new_w512", "random_new_w512"),
        ("ring_16_teams", "random_16_teams"),
        ("ring_32_teams", "random_32_teams"),
        ("points", "scattered"),
    ):
        x, y = pairs(a), pairs(b)
        print(f"  {a} {x.mean():.0%}, {b} {y.mean():.0%}: p = {permutation_test(x, y):.3f}")
    grids = [permutation_test(pairs(f"{g}_w512"), pairs("random_w512")) for g in ("grid2", "grid3")]
    print("  grids against random_w512, Holm-corrected:", ", ".join(f"p = {p:.3f}" for p in holm(grids)))


if __name__ == "__main__":
    main()
