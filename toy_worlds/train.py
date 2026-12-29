"""Train one transformer on one world."""

import math

import torch
import torch.nn.functional as F

from .model import DEVICE, Transformer
from .worlds import CITY, IN, PEOPLE, VOCAB


def question_rows(world):
    """All training sentences `A vs B answer`, grouped by question and answer."""
    a, b = world.trained.nonzero(as_tuple=True)
    groups = []
    for q in world.questions:
        answer = q.answers[a, b]
        rows = torch.stack([a, torch.full_like(a, q.word), b, q.first_answer + answer], 1)
        groups += [rows[answer == k].to(DEVICE) for k in range(q.n_answers)]
    return groups


def city_rows(world):
    """`A in city`"""
    people = torch.arange(PEOPLE)
    return torch.stack([people, torch.full_like(people, IN), CITY + world.city], 1).to(DEVICE)


def fact_rows(world):
    """`A fact yes/no`. Each fact has its own token, and two more tokens stand for no and yes."""
    n = len(world.facts)
    person, fact = torch.cartesian_prod(torch.arange(PEOPLE), torch.arange(n)).T
    return torch.stack([person, VOCAB + fact, VOCAB + n + world.facts[fact, world.team[person]]], 1).to(DEVICE)


def train(world, width, learning_rate, init_seed, batch_seed, steps=4000):
    """Each batch has 2,048 comparisons split evenly over the answers, 256 cities and, if there are any, 1,024 facts."""
    torch.manual_seed(init_seed)
    model = Transformer(world.vocab, width).to(DEVICE)
    torch.manual_seed(batch_seed)

    questions, cities = question_rows(world), city_rows(world)
    facts = None if world.facts is None else fact_rows(world)

    def draw(rows, size):
        return rows[torch.randint(len(rows), (size,), device=DEVICE)]

    def loss_on(rows):
        return F.cross_entropy(model(rows[:, :-1])[:, -1], rows[:, -1])

    optimizer = torch.optim.AdamW(model.parameters(), learning_rate, weight_decay=0.0)
    for step in range(1, steps + 1):
        warmup, cosine = min(1, step / 100), 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * warmup * (0.02 + 0.98 * cosine)
        loss = loss_on(torch.cat([draw(rows, 2048 // len(questions)) for rows in questions]))
        loss = loss + 0.3 * loss_on(draw(cities, 256))
        if facts is not None:
            loss = loss + loss_on(draw(facts, 1024))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()
