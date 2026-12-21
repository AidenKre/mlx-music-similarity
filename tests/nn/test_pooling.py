"""Combining the rows of an array into one row, under a rule that has a name.

A method that cuts a track into pieces gets a row of values for each piece, and a track has
one vector. The rows are combined column by column: value j of the result is made from value
j of every row and from nothing else. There are three rules. "mean" takes the mean of the
column and "max" its greatest value. "median" takes the value in the middle once the column
is put in order, or halfway between the two in the middle when the number of rows is even.
"""

from collections.abc import Callable

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import to_list
from mlx_music_similarity.nn._pooling import RULES, combine_rows

# The types of the helpers that the conftest files hand out.
type IsEvaluated = Callable[[mx.array], bool]

EVERY_RULE = ["mean", "max", "median"]

# Three rows of two values. Neither column is in order, the greatest value of each column is
# in a different row, and no row is the answer under any rule.
#
#     column 0 holds 2, 9, 1: they add up to 12 and in order are 1, 2, 9
#     column 1 holds 9, -3, 0: they add up to 6 and in order are -3, 0, 9
THREE_ROWS = [[2.0, 9.0], [9.0, -3.0], [1.0, 0.0]]
MEAN_OF_THREE = [4.0, 2.0]
MAX_OF_THREE = [9.0, 9.0]
MEDIAN_OF_THREE = [2.0, 0.0]

# The same with a fourth row, so that no single value is in the middle of a column.
#
#     column 0 holds 2, 9, 1, 4: they add up to 16 and in order are 1, 2, 4, 9
#     column 1 holds 9, -3, 0, 5: they add up to 11 and in order are -3, 0, 5, 9
FOUR_ROWS = [*THREE_ROWS, [4.0, 5.0]]
MEAN_OF_FOUR = [4.0, 2.75]
MAX_OF_FOUR = [9.0, 9.0]
MEDIAN_OF_FOUR = [3.0, 2.5]

# Every value above is a multiple of a quarter that float32 holds exactly, and so is every
# answer, so only the dividing in a mean can round, by a few parts in ten million. The
# answers of two rules for the same column differ by a quarter or more.
TOLERANCE = 1e-5


def not_worked_out(rows: list[list[float]], dtype: mx.Dtype = mx.float32) -> mx.array:
    """Return the rows as an array that does not hold its values yet.

    It is the result of a sum that has not been worked out, as the rows of a track are when
    they are combined.
    """
    return mx.array(rows, dtype=dtype) + 0.0


def combined(rows: list[list[float]], rule: str) -> list[float]:
    """Return the values of the rows combined under the rule."""
    return to_list(combine_rows(not_worked_out(rows), rule=rule), float)


def test_rules_are_mean_max_and_median() -> None:
    assert list(RULES) == EVERY_RULE


@pytest.mark.parametrize(
    ("rows", "expected"), [(THREE_ROWS, MEAN_OF_THREE), (FOUR_ROWS, MEAN_OF_FOUR)]
)
def test_mean_is_the_mean_of_each_column(rows: list[list[float]], expected: list[float]) -> None:
    assert combined(rows, "mean") == pytest.approx(expected, abs=TOLERANCE)


@pytest.mark.parametrize(
    ("rows", "expected"), [(THREE_ROWS, MAX_OF_THREE), (FOUR_ROWS, MAX_OF_FOUR)]
)
def test_max_is_the_greatest_value_of_each_column(
    rows: list[list[float]], expected: list[float]
) -> None:
    assert combined(rows, "max") == pytest.approx(expected, abs=TOLERANCE)


def test_median_of_an_odd_number_of_rows_is_the_middle_value_of_each_column() -> None:
    assert combined(THREE_ROWS, "median") == pytest.approx(MEDIAN_OF_THREE, abs=TOLERANCE)


def test_median_of_an_even_number_of_rows_is_halfway_between_the_two_middle_values() -> None:
    assert combined(FOUR_ROWS, "median") == pytest.approx(MEDIAN_OF_FOUR, abs=TOLERANCE)


@pytest.mark.parametrize("rule", EVERY_RULE)
def test_a_single_row_is_returned_as_it_is_under_every_rule(rule: str) -> None:
    row = [7.0, -2.0, 0.5]

    assert combined([row], rule) == pytest.approx(row, abs=TOLERANCE)


@pytest.mark.parametrize("rule", EVERY_RULE)
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_result_has_a_value_for_each_column_and_the_type_of_the_rows(
    rule: str, dtype: mx.Dtype
) -> None:
    result = combine_rows(not_worked_out(FOUR_ROWS, dtype), rule=rule)

    assert result.shape == (2,)
    assert result.dtype == dtype


@pytest.mark.parametrize("rule", EVERY_RULE)
def test_result_is_not_evaluated_when_it_is_returned(rule: str, is_evaluated: IsEvaluated) -> None:
    rows = not_worked_out(FOUR_ROWS)

    result = combine_rows(rows, rule=rule)

    assert not is_evaluated(result)
    assert not is_evaluated(rows)


def test_unknown_rule_raises_value_error() -> None:
    with pytest.raises(ValueError):
        combine_rows(not_worked_out(THREE_ROWS), rule="mode")


def test_error_for_an_unknown_rule_gives_its_name_and_the_rules_there_are() -> None:
    with pytest.raises(ValueError) as caught:
        combine_rows(not_worked_out(THREE_ROWS), rule="mode")

    message = str(caught.value)
    assert "'mode'" in message
    for rule in EVERY_RULE:
        assert repr(rule) in message


@pytest.mark.parametrize("rule", EVERY_RULE)
def test_no_rows_raise_value_error_under_every_rule(rule: str) -> None:
    with pytest.raises(ValueError, match="at least one row"):
        combine_rows(mx.zeros((0, 2)), rule=rule)
