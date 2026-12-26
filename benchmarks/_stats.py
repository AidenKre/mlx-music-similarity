"""The statistics a claim of the benchmark rests on.

Times are skewed: most rounds are alike and now and then one is slow. A system is therefore
summed up by the median of its times, and how well that median is known is found without
assuming any distribution, by the bootstrap. The rounds that were measured are drawn from
again, with replacement, until there are as many as there are rounds; the median of such a
resample is one value the median might as well have had. A few thousand resamples show how
far it moves, and the range that holds the middle 95% of them is the interval given here.

Rounds that are close in time are alike more often than rounds far apart: other work on the
machine comes and goes over many rounds. Rounds drawn one by one would take every round for
a fresh piece of evidence, and give intervals that are too narrow. So the rounds are drawn
in blocks of consecutive rounds, a moving-block bootstrap: a block starts at any round and
takes the rounds after it, going on from the first round past the last, so that every round
is drawn as often as any other. The longer the blocks, the more of that likeness they keep,
and the fewer of them a resample holds. `block_length` gives the length the benchmark uses.

Two systems are compared by the ratio of their medians, and the interval of the ratio comes
from the same resamples. A round measures every system, so a resample is made of the same
whole rounds for every system: what made a round slow for one system and for the other stays
together.

Everything works on plain numbers, one for each kept round of a system, in the order of the
rounds. The draws come from a generator made from a seed for each call, so the same numbers
and the same seed give the same answer whatever was computed before.
"""

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

# How many resamples an interval is taken from. An end of the interval is a percentile of the
# resampled values, found by counting, and so depends on the draws: another seed can give
# another end. The median of a resample takes few distinct values, a measured time or half way
# between two of them, so an end is one of those as well. When close to 2.5% of the resampled
# medians lie beyond such a value, the draws decide whether the end is that value or the next
# one, and it moves by the whole gap between the two. On real samples the choice of seed
# alone has moved an end by up to about 2% of the median, which is as much as the rule that
# ends a run allows. More resamples do not remove that, since the values an end can take
# stay as few and as far apart: ten times as many moved it as far. The seed is fixed
# instead, by the default every function here has for it, so that the rule and the summary
# take the same interval from the same times.
RESAMPLES = 2000

# An interval leaves out this share of the resampled values at each end: 2.5%, as a divisor.
_SHARE_LEFT_OUT = 40


@dataclass(frozen=True)
class Interval:
    """The two ends of a 95% confidence interval."""

    low: float
    high: float


def median(values: Sequence[float]) -> float:
    """Give the median: the middle value, or half way between the two middle ones.

    There is no median of no values, and asking for it is an error.
    """
    if not values:
        raise ValueError("there is no median of no values")
    return statistics.median(values)


def block_length(rounds: int) -> int:
    """Give how many rounds in a row a block of a resample holds, for so many rounds.

    It is the cube root of the number of rounds, rounded, and at least 1: 3 for 30 rounds,
    5 for the 100 of a full run. The length was checked by simulation, of 1000 runs of 100
    rounds of two identical systems, with rounds as alike from one to the next as at the
    level of the network in a run of the benchmark under load, a correlation of 0.6 and of
    0.73 between a round and the one after it, and with rounds not alike at all. Rounds
    drawn one by one called the two systems different in 21% and 32% of those runs, and in
    3.4% where the rounds were not alike. Blocks of this length did so in 8.3%, 13% and
    3.9%. Blocks twice as long did somewhat better where the rounds were alike, 7.3% and
    10%, and worse where they were not, 5.5%. No length that was tried came down to the 5%
    a 95% interval should give where the rounds were alike, so the intervals of a run under
    load are still narrower than the truth. This length depends on the number of rounds
    alone, so it is known before any time is measured.
    """
    return max(1, round(math.cbrt(rounds)))


def median_interval(
    values: Sequence[float],
    *,
    block: int | None = None,
    seed: int = 0,
    resamples: int = RESAMPLES,
) -> Interval:
    """Give the 95% interval of the median of the values, by the moving-block bootstrap.

    A resample draws blocks of `block` consecutive values, with replacement, until it has as
    many values as there are, and its median is taken; without `block`, the length is the
    one `block_length` gives for so many values. The medians of all the resamples are
    sorted, and `resamples // 40` of them are left out at each end: the interval runs from
    the lowest to the highest of those that remain. With 2000 resamples those are the 51st
    from the bottom and the 51st from the top.

    Fewer than two values say nothing of how far the median moves, and are refused. So is a
    block of no values, or of more values than there are.
    """
    (medians,) = _resampled_medians([values], block, seed, resamples)
    return _middle(medians)


def median_ratio(numerator: Sequence[float], denominator: Sequence[float]) -> float:
    """Give the median of the first system's times divided by the median of the second's.

    The two hold the times of the same rounds, so they must be of the same length.
    """
    _check_same_rounds(numerator, denominator)
    return median(numerator) / median(denominator)


def median_ratio_interval(
    numerator: Sequence[float],
    denominator: Sequence[float],
    *,
    block: int | None = None,
    seed: int = 0,
    resamples: int = RESAMPLES,
) -> Interval:
    """Give the 95% interval of the ratio of two systems' medians, by the moving-block bootstrap.

    The two hold the times of the same rounds, in the same order, so they must be of the same
    length. A resample draws blocks of positions, as `median_interval` draws blocks of
    values, and takes the times at those positions from both systems: the two times of a
    round are drawn together or not at all. The ratio of the two medians of every resample
    is taken, and the ends are picked from the sorted ratios as `median_interval` picks them
    from the medians.

    Fewer than two rounds are refused, and so is a block that `median_interval` refuses.
    """
    _check_same_rounds(numerator, denominator)
    above, below = _resampled_medians([numerator, denominator], block, seed, resamples)
    return _middle([top / bottom for top, bottom in zip(above, below, strict=True)])


def precision(
    values: Sequence[float],
    *,
    block: int | None = None,
    seed: int = 0,
    resamples: int = RESAMPLES,
) -> float:
    """Say how far the 95% interval of the median reaches from it, as a fraction of the median.

    The interval need not reach as far below the median as above it: the answer is for the
    end that is further away. A value of 0.02 means that end is 2% of the median from it.
    The interval is taken as `median_interval` takes it, in blocks of `block` values.
    """
    middle = median(values)
    interval = median_interval(values, block=block, seed=seed, resamples=resamples)
    return max(middle - interval.low, interval.high - middle) / middle


def _check_same_rounds(numerator: Sequence[float], denominator: Sequence[float]) -> None:
    """Refuse two systems whose times cannot be of the same rounds."""
    if len(numerator) != len(denominator):
        raise ValueError(
            "the two systems must have the same number of rounds: "
            f"they have {len(numerator)} and {len(denominator)} times"
        )


def _resampled_medians(
    systems: Sequence[Sequence[float]], block: int | None, seed: int, resamples: int
) -> list[list[float]]:
    """Give, for each system, the medians of its times over the same resamples of the rounds.

    The systems have a time of every round each. A resample draws the first round of each of
    its blocks, every round as likely as any other, and the block takes that round and the
    ones after it, going on from the first round past the last. The last block is cut where
    the resample has as many rounds as there are. One draw of positions makes a resample of
    all the systems, so the medians at one place in the lists are of the same rounds.
    """
    rounds = len(systems[0])
    if rounds < 2:
        raise ValueError(f"an interval needs at least two values, and there are {rounds}")
    length = block_length(rounds) if block is None else block
    if not 1 <= length <= rounds:
        raise ValueError(
            f"a block holds from 1 to {rounds} rounds here, the number there are, "
            f"and it was asked to hold {length}"
        )
    rng = random.Random(seed)
    starts = range(rounds)
    blocks = -(-rounds // length)
    medians: list[list[float]] = [[] for _ in systems]
    for _ in range(resamples):
        drawn = [
            (start + step) % rounds
            for start in rng.choices(starts, k=blocks)
            for step in range(length)
        ][:rounds]
        for of_system, system in zip(medians, systems, strict=True):
            of_system.append(statistics.median([system[position] for position in drawn]))
    return medians


def _middle(estimates: Sequence[float]) -> Interval:
    """Give the range of the estimates that leaves out 2.5% of them at each end."""
    ordered = sorted(estimates)
    left_out = len(ordered) // _SHARE_LEFT_OUT
    return Interval(ordered[left_out], ordered[-1 - left_out])
