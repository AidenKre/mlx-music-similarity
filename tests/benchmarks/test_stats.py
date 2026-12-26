"""The statistics of the benchmark: medians and their bootstrap intervals.

The samples here are chosen so that the answer follows from reasoning, and nothing is held to
the digits one seed happens to give. Three kinds come back again and again:

- Equal values. Every resample has the same median, so an interval has no width.
- Steady values, all within 1% of each other. An interval never reaches outside its sample,
  so both of its ends are within 1% of the median.
- Split values, half of them 1 and half of them 2. Close to half of the resamples have more
  ones than twos and close to half have more twos, so the interval runs from 1 to 2: far
  wider than 2% of a median that is 1, 1.5 or 2.
"""

import random
from collections.abc import Sequence

import pytest

from benchmarks._stats import (
    block_length,
    median,
    median_interval,
    median_ratio,
    median_ratio_interval,
    precision,
)

# Comparisons of floats that should agree but for rounding.
TOLERANCE = 1e-9


def equal(count: int) -> list[float]:
    """Give so many values that are all the same."""
    return [5.0] * count


def steady(count: int) -> list[float]:
    """Give so many values spaced evenly from 99.5 to 100.5, in a mixed order."""
    return mixed([99.5 + position / (count - 1) for position in range(count)])


def split(count: int) -> list[float]:
    """Give so many values that are 1 and 2 in turn."""
    return [1.0 + position % 2 for position in range(count)]


def mixed(values: Sequence[float], seed: int = 0) -> list[float]:
    """Give the values in an order shuffled from the seed."""
    return random.Random(seed).sample(values, len(values))


# The whole numbers from 1 to 101 in a mixed order: the median is 51, and far from both ends.
SCATTERED = mixed([float(number) for number in range(1, 102)])


def test_the_median_of_an_odd_number_of_values_is_the_middle_one() -> None:
    assert median([5.0, 1.0, 9.0, 3.0, 4.0]) == pytest.approx(4.0, abs=TOLERANCE)


def test_the_median_of_an_even_number_of_values_is_half_way_between_the_middle_two() -> None:
    assert median([8.0, 1.0, 4.0, 3.0]) == pytest.approx(3.5, abs=TOLERANCE)


def test_the_median_of_no_values_is_refused() -> None:
    with pytest.raises(ValueError, match="no values"):
        median([])


def test_the_interval_of_a_median_contains_the_median() -> None:
    interval = median_interval(SCATTERED, seed=1)

    assert interval.low < 51.0 < interval.high


def test_the_interval_of_a_median_leaves_out_the_resampled_medians_at_both_far_ends() -> None:
    interval = median_interval(SCATTERED, block=1, seed=1)

    # Drawn one by one, a resample of 1 to 101 has its median at or below j when at least 51
    # of its 101 draws are at or below j, and each draw is with probability j / 101. That
    # binomial probability passes 2.5% at j = 41 and 97.5% at j = 61. A few thousand
    # resamples find those two points to within a step or two.
    assert 38.0 <= interval.low <= 44.0
    assert 58.0 <= interval.high <= 64.0


def test_the_interval_of_a_median_is_the_middle_95_percent_of_the_resampled_medians() -> None:
    values = mixed([float(number) for number in range(1, 402)])

    interval = median_interval(values, block=1, seed=1)

    # By the reasoning of the test above, with 401 draws of which 201 decide: the probability
    # passes 2.5% at j = 181 and 97.5% at j = 221. It passes 5% and 95% at j = 185 and
    # j = 217, so on this many values an interval that left out twice as much at each end
    # would be seen: its ends would be four steps further in, and the resamples find a
    # point to within a step or two.
    assert 179.0 <= interval.low <= 183.0
    assert 219.0 <= interval.high <= 223.0


def test_the_median_of_a_resample_of_an_even_number_is_half_way_between_its_middle_two() -> None:
    interval = median_interval([1.0] * 5 + [3.0], block=1, seed=1)

    # Drawn one by one, a resample of these six has as many threes as ones in 5.4% of the
    # draws, and its median is then 2, half way between the two. It has more threes in 0.9%
    # of them, and only then is its median 3. The upper end leaves out 2.5%, so it is a
    # resample whose median is 2.
    assert interval.high == pytest.approx(2.0, abs=TOLERANCE)


def test_the_interval_of_equal_values_has_no_width() -> None:
    interval = median_interval(equal(30), seed=1)

    assert interval.low == pytest.approx(5.0, abs=TOLERANCE)
    assert interval.high == pytest.approx(5.0, abs=TOLERANCE)


def test_the_same_seed_gives_the_same_interval_whatever_was_computed_before() -> None:
    first = median_interval(SCATTERED, seed=7)
    median_interval(steady(40), seed=8)
    median_ratio_interval(split(30), steady(30), seed=9)
    random.seed(10)
    random.random()

    assert median_interval(SCATTERED, seed=7) == first


def test_an_interval_leaves_the_shared_random_generator_as_it_was() -> None:
    random.seed(3)
    before = random.getstate()

    median_interval(SCATTERED, seed=1)
    median_ratio_interval(SCATTERED, SCATTERED, seed=1)

    assert random.getstate() == before


@pytest.mark.parametrize("count", [0, 1])
def test_an_interval_of_fewer_than_two_values_is_refused(count: int) -> None:
    with pytest.raises(ValueError, match="at least two"):
        median_interval(equal(count), seed=1)


def test_the_number_of_resamples_can_be_set() -> None:
    interval = median_interval(SCATTERED, seed=1, resamples=1)

    # The median of the one resample is all there is to pick either end from. With the usual
    # number of resamples the ends of this sample are about twenty apart.
    assert interval.low == pytest.approx(interval.high, abs=TOLERANCE)


def in_turn(count: int, period: int) -> list[float]:
    """Give so many values that run 1, 2 and on up to `period`, and then again from 1."""
    return [1.0 + position % period for position in range(count)]


def test_a_resample_is_made_of_blocks_of_consecutive_rounds() -> None:
    interval = median_interval(in_turn(30, 2), block=2, seed=1)

    # The values are 1 and 2 in turn, so any two consecutive rounds are a 1 and a 2. A
    # resample of fifteen such blocks has as many ones as twos, and its median is 1.5 every
    # time. Rounds drawn one by one would give resamples with more of the one or the other.
    assert interval.low == pytest.approx(1.5, abs=TOLERANCE)
    assert interval.high == pytest.approx(1.5, abs=TOLERANCE)


def test_a_block_that_runs_past_the_last_round_goes_on_from_the_first() -> None:
    interval = median_interval(SCATTERED, block=len(SCATTERED), seed=1)

    # A block as long as the sample, from wherever it starts, holds every round once.
    assert interval.low == pytest.approx(51.0, abs=TOLERANCE)
    assert interval.high == pytest.approx(51.0, abs=TOLERANCE)


def test_a_block_of_one_round_draws_the_rounds_one_by_one() -> None:
    interval = median_interval(in_turn(30, 2), block=1, seed=1)

    assert interval.low == pytest.approx(1.0, abs=TOLERANCE)
    assert interval.high == pytest.approx(2.0, abs=TOLERANCE)


def test_the_last_block_of_a_resample_is_cut_to_the_number_of_rounds() -> None:
    interval = median_interval([1.0, 1.0, 5.0], block=2, seed=1)

    # Two blocks of two rounds are drawn and the fourth value is dropped, so the median of a
    # resample is one of its three values. It is 5 in two resamples of nine: when a block
    # that holds the 5 is followed by the block that starts with it. Were all four values
    # kept, a resample with two fives would have 3 for its median, and none would have 5.
    assert interval.high == pytest.approx(5.0, abs=TOLERANCE)


@pytest.mark.parametrize("block", [0, 31])
def test_a_block_of_no_rounds_or_of_more_rounds_than_there_are_is_refused(block: int) -> None:
    with pytest.raises(ValueError, match="block"):
        median_interval(in_turn(30, 2), block=block, seed=1)


def test_the_two_systems_of_a_ratio_are_drawn_from_the_same_rounds_in_a_block() -> None:
    rising = [float(number) for number in range(1, 42)]

    interval = median_ratio_interval([2.0 * value for value in rising], rising, block=5, seed=1)

    # In every round the first system took twice as long as the second, so a resample of the
    # same rounds of both has two medians in the ratio 2. Were the blocks drawn for each
    # system apart, the late rounds of one would be set against the early rounds of the other.
    assert interval.low == pytest.approx(2.0, abs=TOLERANCE)
    assert interval.high == pytest.approx(2.0, abs=TOLERANCE)


@pytest.mark.parametrize(
    ("rounds", "block"),
    [(2, 1), (3, 1), (4, 2), (26, 3), (30, 3), (64, 4), (91, 4), (92, 5), (125, 5), (200, 6)],
)
def test_the_length_of_a_block_is_the_cube_root_of_the_number_of_rounds_rounded(
    rounds: int, block: int
) -> None:
    assert block_length(rounds) == block


def test_an_interval_is_taken_in_blocks_of_the_length_the_rule_gives() -> None:
    # 27 rounds give blocks of 3, and the values run 1, 2, 3 in turn: every block holds each
    # of them once, and every resample has 2 for its median. In blocks of one round, or of
    # two or four, resamples hold more of one value than of another.
    interval = median_interval(in_turn(27, 3), seed=1)

    assert interval.low == pytest.approx(2.0, abs=TOLERANCE)
    assert interval.high == pytest.approx(2.0, abs=TOLERANCE)


def test_the_ratio_of_medians_is_the_first_median_over_the_second() -> None:
    assert median_ratio([30.0, 10.0, 20.0], [4.0, 8.0, 5.0]) == pytest.approx(4.0, abs=TOLERANCE)


def test_the_interval_of_a_ratio_contains_the_ratio() -> None:
    first, second = SCATTERED, mixed(SCATTERED, seed=1)

    interval = median_ratio_interval(first, second, seed=1)

    assert interval.low < median_ratio(first, second) < interval.high


def test_the_same_seed_gives_the_same_interval_of_a_ratio_whatever_was_computed_before() -> None:
    other = mixed(SCATTERED, seed=1)
    first = median_ratio_interval(SCATTERED, other, seed=7)
    median_ratio_interval(other, SCATTERED, seed=8)
    median_interval(steady(40), seed=9)

    assert median_ratio_interval(SCATTERED, other, seed=7) == first


def test_a_ratio_is_resampled_a_whole_round_at_a_time() -> None:
    doubled = [2.0 * value for value in SCATTERED]

    interval = median_ratio_interval(doubled, SCATTERED, seed=1)

    # In every round the first system took twice as long as the second. A resample made of
    # whole rounds keeps that, so its two medians are in the ratio 2 as well, however far they
    # are from the medians of the sample. Were the two systems resampled apart, the ratios
    # would be spread like those of the next test.
    assert interval.low == pytest.approx(2.0, abs=TOLERANCE)
    assert interval.high == pytest.approx(2.0, abs=TOLERANCE)


def test_rounds_that_pull_two_systems_apart_give_their_ratio_a_wide_interval() -> None:
    rising = [float(number) for number in range(1, 42)]
    falling = rising[::-1]

    interval = median_ratio_interval(rising, falling, seed=1)

    # Both medians are 21. A resample that leans to the late rounds has a higher median of the
    # one and a lower median of the other, so the ratio moves twice over: the middle 95% of
    # the resamples reach about six places each way, to ratios near 27 / 15 and 15 / 27.
    assert interval.low < 0.8
    assert interval.high > 1.25


def test_a_ratio_of_samples_of_unequal_length_is_refused() -> None:
    with pytest.raises(ValueError, match="same number of rounds"):
        median_ratio(equal(30), equal(29))
    with pytest.raises(ValueError, match="same number of rounds"):
        median_ratio_interval(equal(30), equal(29), seed=1)


@pytest.mark.parametrize(
    "values",
    [
        # The median is 100, in more than half of the resamples too; in more than a quarter
        # of them most draws are 150. The interval runs from 100 to 150.
        [100.0] * 16 + [150.0] * 14,
        # The same the other way round: the interval runs from 50 to 100.
        [50.0] * 14 + [100.0] * 16,
    ],
)
def test_precision_is_the_further_end_of_the_interval_as_a_fraction_of_the_median(
    values: list[float],
) -> None:
    assert precision(values, seed=1) == pytest.approx(0.5, abs=TOLERANCE)
