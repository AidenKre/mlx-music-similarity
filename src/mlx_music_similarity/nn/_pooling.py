"""Combining the rows of an array into one row.

A method that cuts a track into pieces works out a row of values for each piece, and a track
is given one vector. So the rows are combined, column by column, under a rule the user
chooses by its name.
"""

import mlx.core as mx

# What each rule does to the rows, under the name of the rule.
_REDUCTIONS = {"mean": mx.mean, "max": mx.max, "median": mx.median}

RULES: tuple[str, ...] = tuple(_REDUCTIONS)
"""The names of the rules that `combine_rows` knows."""


def combine_rows(rows: mx.array, *, rule: str) -> mx.array:
    """Return one row made from all the rows of an array, column by column.

    Value j of the result is made from value j of every row, and from no other value:

    - "mean" gives the mean of the column.
    - "max" gives the greatest value of the column.
    - "median" gives the value in the middle of the column once it is put in order. With an
      even number of rows there are two in the middle, and it gives the mean of the two.

    A single row is returned as it is under every rule.

    Nothing is evaluated here: the result is worked out when the caller asks for it.

    Args:
        rows: A floating-point array of shape (rows, values), with at least one row.
        rule: The name of the rule, which is one of `RULES`.

    Returns:
        An array of shape (values,), of the same type as the rows.

    Raises:
        ValueError: `rule` is not the name of a rule, or there are no rows. Neither needs
            a value of the array, so this does not evaluate it either.
    """
    if rule not in RULES:
        raise ValueError(
            f"no rule for combining rows is called {rule!r}; "
            f"the rules are {', '.join(map(repr, RULES))}"
        )
    if rows.shape[0] == 0:
        raise ValueError("combining rows takes at least one row, and there are none")
    return _REDUCTIONS[rule](rows, axis=0)
