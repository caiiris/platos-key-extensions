"""Bootstrap intervals that resample whole people or entities."""

import numpy as np


def interval(values, groups=None, draws=10_000, seed=0):
    """95% interval for a mean, resampling groups. Each value is its own group by default."""
    values = np.asarray(values, float)
    names = sorted(set(groups)) if groups is not None else range(len(values))
    index = {g: i for i, g in enumerate(names)}
    at = [index[g] for g in groups] if groups is not None else np.arange(len(values))
    totals, sizes = np.zeros(len(index)), np.zeros(len(index))
    np.add.at(totals, at, values)
    np.add.at(sizes, at, 1)
    n = len(index)
    w = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, draws)
    return [float(x) for x in np.percentile((w @ totals) / (w @ sizes), [2.5, 97.5])]
