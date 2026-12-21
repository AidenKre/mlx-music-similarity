"""The loop every measurement of the benchmark is taken in.

Systems are compared in rounds. A round measures every system once, in an order shuffled
anew for that round, so that what changes while the benchmark runs (the machine warming up,
other programs waking) falls on all the systems alike and not on the one that happens to run
last. The first few rounds are run like the others and thrown away: that is where a system
loads its model and compiles what it compiles.

The loop knows nothing of what is measured. A system is a name and a function that takes one
sample, and a sample may be anything: it is kept and never looked into. How many rounds are
kept is given to it, and the samples have no part in it.
"""

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Rounds[S]:
    """What the kept rounds of a run measured.

    Every system has one sample of every kept round, in the order of the rounds: the samples
    at one position, over all the systems, were taken in the same round. `orders` has, at
    that same position, the names of the systems in the order that round ran them. The
    warm-up rounds are in neither.
    """

    samples: dict[str, list[S]]
    orders: list[tuple[str, ...]]


def run_rounds[S](
    systems: Mapping[str, Callable[[], S]],
    rounds: int,
    rng: random.Random,
    *,
    warm_up: int = 3,
) -> Rounds[S]:
    """Measure the systems in so many rounds after the warm-up rounds, and keep those.

    The warm-up rounds come first, and nothing of them is kept. Then `rounds` rounds are run
    and kept, whatever their samples are.

    The order of every round, the warm-up rounds too, is a shuffle by `rng` of the names as
    `systems` gives them. Nothing else is drawn from `rng`, so the same systems and the same
    seed give the same orders.

    An error a system raises is not caught: it ends the run.
    """
    samples: dict[str, list[S]] = {name: [] for name in systems}
    orders: list[tuple[str, ...]] = []
    for _ in range(warm_up):
        _measure_round(systems, rng)
    for _ in range(rounds):
        measured = _measure_round(systems, rng)
        orders.append(tuple(measured))
        for name, sample in measured.items():
            samples[name].append(sample)
    return Rounds(samples, orders)


def check_then_measure[R](levels: Mapping[str, Callable[[], Callable[[], R]]]) -> dict[str, R]:
    """Check every level before the first of them is measured, and give what measuring gave.

    A level is a function that makes the level ready and checks what it has to, and gives
    back the function that measures it. The levels are checked in the order given, and only
    when all of them have been are they measured, in the same order. So a level that fails
    its check, by raising an error, costs nothing that was measured before it.

    The function that measures a level is let go of as soon as it has been called, and with
    it whatever the level loaded to be measured, so that the levels still to come are not
    measured beside the models of the levels before them.

    Returns:
        What measuring each level gave, by the name of the level and in the order given.
    """
    checked = {name: check() for name, check in levels.items()}
    measured: dict[str, R] = {}
    for name in list(checked):
        measured[name] = checked.pop(name)()
    return measured


def _measure_round[S](systems: Mapping[str, Callable[[], S]], rng: random.Random) -> dict[str, S]:
    """Measure every system once in a fresh shuffled order, and give the samples in that order."""
    order = list(systems)
    rng.shuffle(order)
    return {name: systems[name]() for name in order}
