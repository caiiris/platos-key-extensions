"""Draw every figure in figures/ from the saved results. Takes a few seconds and needs no models.

python make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from platos_key.maps import PlatosKey
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr

from toy_worlds import worlds
from toy_worlds.transfer import remove_city

HERE = Path(__file__).resolve().parent
TOY = HERE / "toy_worlds" / "results"
BLUE, RED, GOLD, TEAL, GREY, INK = "#2b4c7e", "#a63d2f", "#d8a23c", "#4f8f8b", "#cdd1d6", "#22252b"
ORDER = LinearSegmentedColormap.from_list("order", [BLUE, "#8fa9c9", "#d9d5cf", "#d99a83", RED])
WHEEL = LinearSegmentedColormap.from_list("wheel", [BLUE, "#5c9ea3", "#d8b25c", "#b5533c", "#7a4a73", BLUE])
DISTANCE = LinearSegmentedColormap.from_list("distance", ["#d8f1eb", "#66b1b3", "#285f90", "#112641"])
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.loads((TOY / f"{name}.json").read_text())


def mean(name, measure):
    return np.mean([p[measure] for p in load(name)["pairs"]])


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------- the five worlds ----------


def person_colors(name, world, first):
    """Colors for the test people that show the structure of each world."""
    # Each person's position in the hidden order that the worlds are built from.
    rank = (world.team * (worlds.PEOPLE // world.n_teams) + world.slot).numpy()[world.test]
    team = world.team.numpy()[world.test]
    if name == "line":
        return ORDER(rank / 255)
    if name == "ladder":
        return ORDER(team / 15)
    if name == "teams":
        return [{0: BLUE, 5: RED, 10: GOLD, 15: TEAL}.get(t, GREY) for t in team]
    if name == "tree":
        return np.array([BLUE, RED, GOLD, TEAL])[rank // 64]
    # Sphere: color by direction in the plane of the sphere that best matches the first model's picture.
    x = torch.randn(worlds.PEOPLE, 8, generator=torch.Generator().manual_seed(11))
    x = (x / x.norm(dim=1, keepdim=True)).numpy()
    plane = np.linalg.lstsq(x - x.mean(0), first - first.mean(0), rcond=None)[0]
    u, v = (x @ (plane / np.linalg.norm(plane, axis=0)))[world.test].T
    return WHEEL((np.arctan2(v, u) / (2 * np.pi)) % 1)


def five_worlds():
    """The test people in two models, after Plato's Key maps the second onto the first."""
    questions = {
        "line": "Who ranks higher?",
        "ladder": "Whose team ranks higher?",
        "sphere": "Is this pair close?",
        "teams": "Same team?",
        "tree": "How closely related?",
    }
    fig, axes = plt.subplots(2, 5, figsize=(9, 3.9), gridspec_kw=dict(wspace=0.08, hspace=0.08))
    with np.load(TOY / "figure_states.npz") as states:
        for (name, question), (top, bottom) in zip(questions.items(), axes.T):
            world = worlds.build(name)
            one, two = (remove_city(world, torch.from_numpy(states[f"{name}_{i}"])) for i in (1, 2))
            key = PlatosKey().fit(two[world.fit], one[world.fit])
            view = torch.linalg.svd(one[world.fit], full_matrices=False).Vh[:2].T
            first = (one @ view).numpy()
            points = first[world.test], (key.transform(two[world.test]).double() @ view).numpy()
            colors = person_colors(name, world, first)
            both = np.vstack(points)
            middle, radius = (both.min(0) + both.max(0)) / 2, np.ptp(both, axis=0).max() * 0.56
            for ax, xy in zip((top, bottom), points):
                ax.scatter(*xy.T, c=colors, s=17, linewidths=0.3, edgecolors="white")
                ax.set(xticks=[], yticks=[], xlim=middle[0] + np.array([-radius, radius]))
                ax.set(ylim=middle[1] + np.array([-radius, radius]), box_aspect=1)
                ax.spines[:].set(visible=True, color="#dfe2e6")
            top.set_title(f"{name.capitalize()}\n", fontsize=11, weight="bold", pad=4)
            top.text(0.5, 1.05, question, transform=top.transAxes, ha="center", fontsize=8, color="#525b68")
            gap = mean(name, "key")
            bottom.text(0.5, -0.17, f"{gap:.0%} of gap closed", transform=bottom.transAxes, ha="center",
                        weight="bold", color=BLUE if gap > 0.5 else RED)  # fmt: skip
    axes[0, 0].set_ylabel("Model 1")
    axes[1, 0].set_ylabel("Model 2")
    save(fig, "five_worlds")


# ---------- answers and distances ----------


def distances():
    """How often two teams' correct answers differ, beside how far apart a model puts them."""
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 4.7), gridspec_kw=dict(wspace=0.16, hspace=0.26))
    titles = {
        "ladder": "Ladder\n16 ranked teams",
        "teams": "Teams\n16 unranked teams",
        "ring_first": "Ring\n64 teams",
        "random_first": "Random neighbors\n64 teams",
    }
    with np.load(TOY / "team_centers.npz") as saved:
        for (name, title), column in zip(titles.items(), axes.T):
            if name == "ladder":
                rank = np.arange(16)
                answers = pdist(np.sign(rank[:, None] - rank[None]).astype(float), "cityblock")
            elif name == "teams":
                answers = pdist(np.eye(16))
            else:
                answers = pdist(saved[f"{name}_graph"].astype(float)).round(4)
            models = [pdist(saved[f"{name}_{i}"]) for i in range(len(load(name)["models"]))]
            shown = 0
            if name != "teams":  # the model closest to the average; for Teams there is no order to compare with
                rho = np.array([spearmanr(answers, m).statistic for m in models])
                shown = int(np.abs(rho - rho.mean()).argmin())
            for ax, values in zip(column, (answers, models[shown])):
                M = squareform((rankdata(values) - 1) / (len(values) - 1))
                np.fill_diagonal(M, np.nan)
                ax.imshow(M, cmap=DISTANCE, vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([0, len(M) - 1], [1, len(M)])
                ax.set_yticks([0, len(M) - 1], [1, len(M)])
                ax.tick_params(length=0, labelsize=7)
                ax.spines[:].set_visible(False)
            column[0].set_title(title, fontsize=9.5, weight="bold")
            column[1].set_xlabel(f"Agreement: {mean(name, 'agreement'):.2f}", fontsize=8)
    axes[0, 0].set_ylabel("Correct answers")
    axes[1, 0].set_ylabel("Inside one model")
    save(fig, "distances")


# ---------- size ----------


def size():
    """Gap closed on the ring and with random neighbors, at five sizes."""
    widths = (64, 128, 256, 384, 512)
    millions = [load(f"ring_w{w}")["parameters"] / 1e6 for w in widths]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    for ax, measure, title in zip(axes, ("key", "ridge"), ("Plato's Key", "Ridge regression")):
        for world, color, label in (("ring", BLUE, "Ring"), ("random", RED, "Random neighbors")):
            values = [[100 * p[measure] for p in load(f"{world}_w{w}")["pairs"]] for w in widths]
            for x, v in zip(millions, values):
                ax.scatter([x] * len(v), v, s=9, color=color, alpha=0.35, linewidths=0)
            ax.plot(millions, np.mean(values, 1), "-o", color=color, ms=4, lw=1.5, label=label)
        ax.set(xscale="log", ylim=(0, 103), xlabel="Parameters")
        ax.set_title(title, loc="left", weight="bold", fontsize=10)
        ax.set_xticks(millions, ["169k", "600k", "2.2M", "4.9M", "8.7M"])
        ax.minorticks_off()
    axes[0].set_ylabel("Gap closed (%)")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, "size")


# ---------- Chinese and English ----------


def languages():
    results = json.loads((HERE / "chinese_english" / "results" / "transfer.json").read_text())
    bars = [
        ("own_state", "Recipient's own state", "#8fa9c9"),
        ("key", "Plato's Key", BLUE),
        ("shuffle_relation", "Names shuffled within question", GREY),
        ("key_shared_answers", "Plato's Key, names with a partner", BLUE),
        ("shuffle_answer", "Names shuffled within answer", GOLD),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.2), sharey=True)
    for ax, direction, title in zip(axes, ("en_to_zh", "zh_to_en"), ("English to Chinese", "Chinese to English")):
        for i, (name, _, color) in enumerate(bars):
            v = results[direction]["accuracy"][name]
            lo, hi = (100 * x for x in v["ci95"])
            ax.barh(i, 100 * v["mean"], color=color, height=0.66)
            ax.plot([lo, hi], [i, i], color=INK, lw=0.9)
            ax.text(hi + 1.2, i, f"{100 * v['mean']:.1f}%", va="center")
        ax.axhline(2.5, color=GREY, lw=0.7)
        ax.set_yticks(range(len(bars)), [b[1] for b in bars])
        ax.set_xlim(0, 72)
        ax.set_title(title, loc="left", weight="bold", fontsize=10)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.supxlabel("Swaps where the recipient gives the new entity's answer (%)", fontsize=9, y=-0.08)
    save(fig, "languages")


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    for draw in (five_worlds, distances, size, languages):
        draw()
