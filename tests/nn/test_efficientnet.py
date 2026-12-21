"""The building blocks of an EfficientNet, and the network made of them.

The first is a convolution followed by an activation. A convolution slides a window, the
kernel, over a grid of cells, and gives for each place it stops the cells under it, each
multiplied by a weight, added up, plus a bias. The grid is taken to be surrounded by zeros,
(kernel - 1) / 2 cells deep on every side, so that a window is centred on a cell even at an
edge. The stride is the number of cells from one stop to the next. The activation is SiLU,
which takes a value x to x * sigmoid(x), and a block can be made without it.

An array is laid out as (batch, height, width, channels). An ordinary convolution adds up
over every channel under the window. A depthwise one keeps the channels apart: channel c of
its output is made from channel c of its input and from no other.

The second is squeeze-and-excitation, which turns each channel up or down by an amount that
depends on all of them. It takes the average of each channel over the grid, which gives one
number a channel. A convolution with a window of one cell makes fewer numbers of those, the
squeezed width, and SiLU follows it. A second one makes a number a channel again, and the
sigmoid, which takes a value x to 1 / (1 + exp(-x)), puts each of them between 0 and 1. Every
cell of a channel is then multiplied by the number of its channel.

The third is the inverted-residual block, which is made of the first two. A convolution with
a window of one cell and SiLU widens the channels to the expanded width, a depthwise one with
SiLU filters each of them, squeeze-and-excitation turns them up or down, and a convolution
with a window of one cell and no activation narrows them to the channels of the output. A
block whose expanded width is the number of its input channels has no first convolution. A
block that keeps both the grid and the number of channels adds what it was given to what it
made.

The network is EfficientNet-B0 as far as its embedding. It is given a patch of a spectrogram,
128 frames by 96 bands, as a grid with one channel. A first convolution, the stem, is followed
by sixteen inverted-residual blocks in seven stages. The blocks of a stage are alike, except
that only the first of them changes the size of the grid and the number of channels. A last
convolution with a window of one cell, the head, widens the channels to 1280, and the average
of each of them over the grid is the embedding of the patch.

The tests of the network are the last in the file. After them comes the list of the names and
shapes of its parameters, which is long.
"""

import math
from collections.abc import Callable

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import flattened_parameters, to_float, to_list
from mlx_music_similarity.nn._efficientnet import (
    ConvActivation,
    EfficientNetB0,
    InvertedResidual,
    SqueezeExcitation,
)

# The types of the helpers that the conftest files hand out.
type IsEvaluated = Callable[[mx.array], bool]

# The grid the network is given: 128 frames by 96 bands.
HEIGHT = 128
WIDTH = 96

# The values in the tests are small whole numbers and halves, and their sums are far below
# the 16 million up to which float32 counts exactly. An average here is a sum divided by a
# power of two, which is exact as well. Only SiLU and the sigmoid round, by a few parts in
# ten million, and the answers theirs could be mistaken for differ by a hundredth or more.
TOLERANCE = 1e-5

# The network is tested with weights and patches drawn at random, so the size of what it
# makes of them is not chosen here, and its tolerance is relative: this part of the largest
# value among the embeddings compared, whatever its sign. float32 keeps about seven digits.
# Through the 81 convolutions of the network the rounding adds up to about one part in a
# million of that largest value, which is what a patch alone and the same patch in a batch
# were seen to differ by. The embeddings of two patches differ by about half of it or more.
RELATIVE_TOLERANCE = 1e-5

# The seed of everything drawn at random here. A test that draws sets it first.
SEED = 0


def sigmoid(value: float) -> float:
    """Return 1 / (1 + exp(-x)) for one value."""
    return 1.0 / (1.0 + math.exp(-value))


def silu(value: float) -> float:
    """Return x * sigmoid(x) for one value."""
    return value / (1.0 + math.exp(-value))


def set_by_hand(block: ConvActivation, weight: mx.array, bias: list[float]) -> ConvActivation:
    """Return the block with the weight and the bias of its convolution replaced.

    The block is told to take them only if they are all of its parameters, each of the
    shape it has already.
    """
    block.load_weights([("conv.weight", weight), ("conv.bias", mx.array(bias))])
    return block


def set_squeeze_by_hand(
    block: SqueezeExcitation,
    *,
    down_weight: list[float],
    down_bias: float,
    up_weight: list[float],
    up_bias: list[float],
) -> SqueezeExcitation:
    """Return a block of squeezed width 1 with the parameters of both convolutions replaced.

    The convolution down has a weight for each channel and one bias. The one back up has a
    weight and a bias for each channel. The block is told to take them only if they are all
    of its parameters, each of the shape it has already.
    """
    block.load_weights(
        [
            ("down.weight", mx.array(down_weight).reshape(1, 1, 1, -1)),
            ("down.bias", mx.array([down_bias])),
            ("up.weight", mx.array(up_weight).reshape(-1, 1, 1, 1)),
            ("up.bias", mx.array(up_bias)),
        ]
    )
    return block


def set_residual_by_hand(block: InvertedResidual, numbers: dict[str, float]) -> InvertedResidual:
    """Return the block with every value of each parameter named replaced by its number.

    A parameter is named in full, as a file of weights names it. One that is not named is
    made zero throughout. The block is told to take them only if they are all of its
    parameters, each of the shape it has already.
    """
    parameters = dict(flattened_parameters(block))
    assert numbers.keys() <= parameters.keys()
    block.load_weights(
        [(name, mx.full(array.shape, numbers.get(name, 0.0))) for name, array in parameters.items()]
    )
    return block


def channels_alike(cells: list[float], *, channels: int) -> mx.array:
    """Return one row of cells in which every channel of a cell holds the number of the cell.

    Like `grid`, it is an input that does not hold its values yet.
    """
    return mx.broadcast_to(mx.array(cells)[None, None, :, None], (1, 1, len(cells), channels)) + 0.0


def grid(rows: list[list[float]]) -> mx.array:
    """Return one grid of a single channel as an input that does not hold its values yet.

    It is the result of a sum that has not been worked out, as what a block is given is.
    """
    return mx.array(rows)[None, :, :, None] + 0.0


def values(output: mx.array) -> list[float]:
    """Return every value of an array, row after row."""
    return to_list(output.flatten(), float)


def network_and_patches(count: int) -> tuple[EfficientNetB0, mx.array]:
    """Return a network and `count` patches, all drawn at random after the seed is set here.

    MLX draws a weight evenly from between -sqrt(1 / n) and sqrt(1 / n), where n is the
    number of values a window covers. A convolution then hands on less than it is given, and
    so does every one after it: the embedding of a patch would be about 1e-12, and what the
    fourth block hands on would be below a ten-thousandth already. That near to 0, SiLU and
    the sigmoid are all but straight lines, and a block could mix up the patches of a batch
    on its way to the sigmoid without moving an embedding by more than the rounding does.

    So every weight is multiplied by sqrt(6). That gives the range of the rule of He and
    others, which was made to keep the size of values through a convolution followed by an
    activation like SiLU. The largest value a part hands on is then about 7 after the stem
    and about a two-hundredth after the head, and that of an embedding is between one and
    two thousandths. The biases are zero either way.

    A value of a patch is drawn from the bell curve around 0 with a spread of 1.
    """
    mx.random.seed(SEED)
    network = EfficientNetB0()
    network.load_weights(
        [(name, array * math.sqrt(6.0)) for name, array in flattened_parameters(network)]
    )
    return network, mx.random.normal((count, HEIGHT, WIDTH))


def largest(array: mx.array) -> float:
    """Return the largest value of an array, whatever its sign."""
    return to_float(mx.abs(array).max())


@pytest.mark.parametrize(
    ("kernel_size", "stride", "expected"),
    [
        (3, 1, (128, 96)),
        (3, 2, (64, 48)),
        (5, 1, (128, 96)),
        (5, 2, (64, 48)),
    ],
)
def test_stride_1_keeps_the_128_by_96_grid_and_stride_2_halves_it(
    kernel_size: int, stride: int, expected: tuple[int, int]
) -> None:
    # One channel in and 32 out, as in the first layer of the network.
    block = ConvActivation(1, 32, kernel_size=kernel_size, stride=stride)

    # The shape is known without any work being done.
    assert block(mx.zeros((2, HEIGHT, WIDTH, 1))).shape == (2, *expected, 32)


@pytest.mark.parametrize(
    ("before", "kernel_size", "stride", "after"),
    [
        # The first layer, then the seven stages, then the last layer.
        ((128, 96), 3, 2, (64, 48)),
        ((64, 48), 3, 1, (64, 48)),
        ((64, 48), 3, 2, (32, 24)),
        ((32, 24), 5, 2, (16, 12)),
        ((16, 12), 3, 2, (8, 6)),
        ((8, 6), 5, 1, (8, 6)),
        ((8, 6), 5, 2, (4, 3)),
        ((4, 3), 3, 1, (4, 3)),
        ((4, 3), 1, 1, (4, 3)),
    ],
)
def test_kernel_and_stride_of_each_layer_of_the_network_give_the_grid_after_it(
    before: tuple[int, int], kernel_size: int, stride: int, after: tuple[int, int]
) -> None:
    # The size of the grid does not depend on the number of channels, so there are few.
    block = ConvActivation(2, 3, kernel_size=kernel_size, stride=stride)

    assert block(mx.zeros((1, *before, 2))).shape == (1, *after, 3)


def test_output_is_the_sum_of_the_cells_under_each_window_plus_the_bias() -> None:
    # A window of 3 by 3 with every weight 1 adds up the cells it covers. On a grid of 3 by
    # 3 only the middle window covers all nine; the others hang over the edge, where there
    # are zeros. No activation, so that the sums can be read.
    block = set_by_hand(
        ConvActivation(1, 1, kernel_size=3, activation=False), mx.ones((1, 3, 3, 1)), [0.5]
    )

    output = block(grid([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]))

    assert output.shape == (1, 3, 3, 1)
    assert values(output) == pytest.approx(
        [
            # 1 + 2 + 4 + 5, then 1 + 2 + 3 + 4 + 5 + 6, then 2 + 3 + 5 + 6, each plus 0.5.
            *[12.5, 21.5, 16.5],
            # 1 + 2 + 4 + 5 + 7 + 8, then all nine, then 2 + 3 + 5 + 6 + 8 + 9.
            *[27.5, 45.5, 33.5],
            # 4 + 5 + 7 + 8, then 4 + 5 + 6 + 7 + 8 + 9, then 5 + 6 + 8 + 9.
            *[24.5, 39.5, 28.5],
        ],
        abs=TOLERANCE,
    )


@pytest.mark.parametrize(
    ("kernel_size", "stride", "covered"),
    [
        # Along one side of a grid of 4 by 4: the number of cells of the grid that are within
        # (kernel - 1) / 2 of the cell a window is centred on. The centres are every cell
        # with stride 1, and cells 0 and 2 with stride 2.
        (3, 1, [2, 3, 3, 2]),
        (5, 1, [3, 4, 4, 3]),
        (3, 2, [2, 3]),
        (5, 2, [3, 4]),
    ],
)
def test_windows_reach_as_far_past_the_first_cell_as_past_the_last(
    kernel_size: int, stride: int, covered: list[int]
) -> None:
    # Every cell is 1 and so is every weight, so an output is the number of cells of the
    # grid under its window: those along the height times those along the width.
    block = set_by_hand(
        ConvActivation(1, 1, kernel_size=kernel_size, stride=stride, activation=False),
        mx.ones((1, kernel_size, kernel_size, 1)),
        [0.0],
    )

    output = block(grid([[1.0] * 4] * 4))

    assert output.shape == (1, len(covered), len(covered), 1)
    assert values(output) == pytest.approx(
        [float(down * across) for down in covered for across in covered], abs=TOLERANCE
    )


def test_output_of_the_convolution_goes_through_silu() -> None:
    # A window of one cell with weight 1 and no bias hands each cell on as it is.
    block = set_by_hand(ConvActivation(1, 1, kernel_size=1), mx.ones((1, 1, 1, 1)), [0.0])
    cells = [-2.0, -1.0, 0.0, 1.0, 2.0]

    output = block(grid([cells]))

    # To three places: -0.238, -0.269, 0, 0.731 and 1.762.
    assert values(output) == pytest.approx([silu(cell) for cell in cells], abs=TOLERANCE)


def test_activation_can_be_switched_off() -> None:
    block = set_by_hand(
        ConvActivation(1, 1, kernel_size=1, activation=False), mx.ones((1, 1, 1, 1)), [0.0]
    )
    cells = [-2.0, -1.0, 0.0, 1.0, 2.0]

    output = block(grid([cells]))

    assert values(output) == pytest.approx(cells, abs=TOLERANCE)


@pytest.mark.parametrize(
    ("kernel_size", "stride", "expected"),
    [
        (3, 1, (128, 96)),
        (3, 2, (64, 48)),
        (5, 1, (128, 96)),
        (5, 2, (64, 48)),
    ],
)
def test_depthwise_block_keeps_the_channel_count(
    kernel_size: int, stride: int, expected: tuple[int, int]
) -> None:
    block = ConvActivation.depthwise(6, kernel_size=kernel_size, stride=stride)

    assert block(mx.zeros((2, HEIGHT, WIDTH, 6))).shape == (2, *expected, 6)


def test_depthwise_block_makes_each_channel_from_the_same_channel_only() -> None:
    # Two channels on a grid of 2 by 2, which a window of 3 by 3 covers wherever it stops.
    # The weights of channel 0 are all 1 and those of channel 1 all 10, so every output of
    # channel 0 is the sum of its cells plus its bias, and every output of channel 1 is ten
    # times the sum of its cells plus its bias.
    weight = mx.stack([mx.ones((3, 3, 1)), 10.0 * mx.ones((3, 3, 1))])
    block = set_by_hand(ConvActivation.depthwise(2, kernel_size=3), weight, [-9.0, 0.5])
    # Channel 0 adds up to 10 and channel 1 to 0.2. Mixing them in would show in both.
    channel_0 = mx.array([[1.0, 2.0], [3.0, 4.0]])
    channel_1 = mx.array([[0.0, 0.0], [0.0, 0.2]])

    output = block(mx.stack([channel_0, channel_1], axis=-1)[None])

    assert output.shape == (1, 2, 2, 2)
    # 10 - 9 is 1, and 10 * 0.2 + 0.5 is 2.5.
    assert values(output[..., 0]) == pytest.approx([silu(1.0)] * 4, abs=TOLERANCE)
    assert values(output[..., 1]) == pytest.approx([silu(2.5)] * 4, abs=TOLERANCE)


@pytest.mark.parametrize(
    ("make", "weight_shape"),
    [
        # A weight is (channels out, kernel height, kernel width, channels in to each one).
        pytest.param(lambda: ConvActivation(3, 8, kernel_size=5), (8, 5, 5, 3), id="5-by-5"),
        pytest.param(
            lambda: ConvActivation(3, 8, kernel_size=1, activation=False),
            (8, 1, 1, 3),
            id="1-by-1-without-activation",
        ),
        pytest.param(
            lambda: ConvActivation.depthwise(8, kernel_size=3, stride=2),
            (8, 3, 3, 1),
            id="depthwise",
        ),
    ],
)
def test_parameters_are_the_weight_and_the_bias_of_the_convolution(
    make: Callable[[], ConvActivation], weight_shape: tuple[int, ...]
) -> None:
    # The parameters under their full names, as a file of weights names them.
    parameters = dict(flattened_parameters(make()))

    shapes = {name: array.shape for name, array in parameters.items()}
    assert shapes == {"conv.weight": weight_shape, "conv.bias": (8,)}


def test_output_is_not_evaluated_when_the_block_is_called(is_evaluated: IsEvaluated) -> None:
    block = ConvActivation(1, 4, kernel_size=3, stride=2)
    given = grid([[1.0, 2.0], [3.0, 4.0]])

    output = block(given)

    assert not is_evaluated(output)
    assert not is_evaluated(given)


@pytest.mark.parametrize(
    ("shape", "squeezed_channels"),
    [
        # What the first block of the network hands it, and what the last one does.
        ((2, 64, 48, 32), 8),
        ((2, 4, 3, 1152), 48),
        # A batch and a grid of other sizes.
        ((5, 7, 1, 6), 2),
    ],
)
def test_squeeze_excitation_output_has_the_shape_of_the_input(
    shape: tuple[int, int, int, int], squeezed_channels: int
) -> None:
    block = SqueezeExcitation(shape[-1], squeezed_channels=squeezed_channels)

    # The shape is known without any work being done.
    assert block(mx.zeros(shape)).shape == shape


def test_squeeze_excitation_scales_each_channel_by_the_sigmoid_of_what_the_averages_give() -> None:
    # Two channels on a grid of 2 by 2, squeezed to a width of 1. The cells of channel 0 add
    # up to 12 and those of channel 1 to 4, so the averages are 3 and 1. No row and no column
    # of either channel has the average of its channel, and the two together average 2.
    channel_0 = mx.array([[1.0, 2.0], [3.0, 6.0]])
    channel_1 = mx.array([[2.0, -1.0], [1.0, 2.0]])
    block = set_squeeze_by_hand(
        SqueezeExcitation(2, squeezed_channels=1),
        # Down: 1 * 3 - 2 * 1 + 1 is 2.
        down_weight=[1.0, -2.0],
        down_bias=1.0,
        # Back up: channel 0 is given what came down as it is, and channel 1 is given 1
        # minus it.
        up_weight=[1.0, -1.0],
        up_bias=[0.0, 1.0],
    )

    output = block(mx.stack([channel_0, channel_1], axis=-1)[None])

    # SiLU takes the 2 to 1.762. Without it the scales below would be 0.881 and 0.269.
    squeezed = silu(2.0)
    # The sigmoid takes 1.762 to 0.853, and 1 - 1.762, which is -0.762, to 0.318.
    scale_0 = sigmoid(squeezed)
    scale_1 = sigmoid(1.0 - squeezed)
    assert output.shape == (1, 2, 2, 2)
    # To three places: 0.853, 1.707, 2.560 and 5.120, then 0.637, -0.318, 0.318 and 0.637.
    assert values(output[..., 0]) == pytest.approx(
        [1.0 * scale_0, 2.0 * scale_0, 3.0 * scale_0, 6.0 * scale_0], abs=TOLERANCE
    )
    assert values(output[..., 1]) == pytest.approx(
        [2.0 * scale_1, -1.0 * scale_1, 1.0 * scale_1, 2.0 * scale_1], abs=TOLERANCE
    )


def test_squeeze_excitation_scales_each_item_of_a_batch_by_its_own_average() -> None:
    # One channel, and both convolutions hand on what they are given: a weight of 1 and no
    # bias. So an item is scaled by the sigmoid of the SiLU of its average.
    block = set_squeeze_by_hand(
        SqueezeExcitation(1, squeezed_channels=1),
        down_weight=[1.0],
        down_bias=0.0,
        up_weight=[1.0],
        up_bias=[0.0],
    )
    # The first item averages 2 and the second -2. The two together average 0, which would
    # scale both by a half.
    first = [1.0, 3.0]
    second = [-3.0, -1.0]

    output = block(mx.concatenate([grid([first]), grid([second])]))

    # To three places, SiLU gives 1.762 and -0.238, and the sigmoid of those is 0.853 and
    # 0.441.
    scale_of_first = sigmoid(silu(2.0))
    scale_of_second = sigmoid(silu(-2.0))
    assert output.shape == (2, 1, 2, 1)
    assert values(output[0]) == pytest.approx(
        [cell * scale_of_first for cell in first], abs=TOLERANCE
    )
    assert values(output[1]) == pytest.approx(
        [cell * scale_of_second for cell in second], abs=TOLERANCE
    )


@pytest.mark.parametrize(
    ("block_input", "channels"),
    [
        # The channels that come into a block of the network, and the channels that reach
        # the squeeze-and-excitation inside it, after the block has widened them. The first
        # block of the network does not widen.
        (32, 32),
        (16, 96),
        (24, 144),
        (192, 1152),
    ],
)
def test_squeeze_excitation_has_the_squeezed_width_it_is_given(
    block_input: int, channels: int
) -> None:
    # In the network the width is a quarter of what came into the block around this one,
    # which cannot be told from the channels this one is handed.
    squeezed_channels = block_input // 4
    block = SqueezeExcitation(channels, squeezed_channels=squeezed_channels)

    # The parameters under their full names, as a file of weights names them.
    parameters = dict(flattened_parameters(block))

    shapes = {name: array.shape for name, array in parameters.items()}
    assert shapes == {
        "down.weight": (squeezed_channels, 1, 1, channels),
        "down.bias": (squeezed_channels,),
        "up.weight": (channels, 1, 1, squeezed_channels),
        "up.bias": (channels,),
    }


def test_squeeze_excitation_output_is_not_evaluated_when_the_block_is_called(
    is_evaluated: IsEvaluated,
) -> None:
    block = SqueezeExcitation(1, squeezed_channels=1)
    given = grid([[1.0, 2.0], [3.0, 4.0]])

    output = block(given)

    assert not is_evaluated(output)
    assert not is_evaluated(given)


@pytest.mark.parametrize(
    (
        "in_channels",
        "expanded_channels",
        "out_channels",
        "kernel_size",
        "stride",
        "before",
        "after",
    ),
    [
        # The first block of each of the seven stages of the network.
        (32, 32, 16, 3, 1, (64, 48), (64, 48)),
        (16, 96, 24, 3, 2, (64, 48), (32, 24)),
        (24, 144, 40, 5, 2, (32, 24), (16, 12)),
        (40, 240, 80, 3, 2, (16, 12), (8, 6)),
        (80, 480, 112, 5, 1, (8, 6), (8, 6)),
        (112, 672, 192, 5, 2, (8, 6), (4, 3)),
        (192, 1152, 320, 3, 1, (4, 3), (4, 3)),
    ],
)
def test_first_block_of_each_stage_gives_the_grid_and_the_channels_after_it(
    in_channels: int,
    expanded_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    before: tuple[int, int],
    after: tuple[int, int],
) -> None:
    block = InvertedResidual(
        in_channels,
        out_channels,
        expanded_channels=expanded_channels,
        kernel_size=kernel_size,
        stride=stride,
    )

    # The shape is known without any work being done.
    assert block(mx.zeros((2, *before, in_channels))).shape == (2, *after, out_channels)


@pytest.mark.parametrize(
    ("channels", "expanded_channels", "kernel_size", "size"),
    [
        # A block after the first of each stage that has more than one.
        (24, 144, 3, (32, 24)),
        (40, 240, 5, (16, 12)),
        (80, 480, 3, (8, 6)),
        (112, 672, 5, (8, 6)),
        (192, 1152, 5, (4, 3)),
    ],
)
def test_later_block_of_a_stage_keeps_the_grid_and_the_channels(
    channels: int, expanded_channels: int, kernel_size: int, size: tuple[int, int]
) -> None:
    block = InvertedResidual(
        channels, channels, expanded_channels=expanded_channels, kernel_size=kernel_size, stride=1
    )

    assert block(mx.zeros((2, *size, channels))).shape == (2, *size, channels)


def test_inverted_residual_expands_filters_each_channel_scales_and_projects_in_that_order() -> None:
    # Four channels in, eight between and one out, on a row of two cells. Every channel of a
    # cell holds the same number, and every weight of a convolution is the same, so all the
    # channels between are alike and one number for each cell tells them all. No bias. The
    # block does not add its input, which has four channels where the output has one.
    block = set_residual_by_hand(
        InvertedResidual(4, 1, expanded_channels=8, kernel_size=3, stride=1),
        {
            # Each of the eight is the sum of the four.
            "expand.conv.weight": 1.0,
            # A window of 3 by 3 covers both cells wherever it stops, so each cell becomes
            # the sum of the two.
            "depthwise.conv.weight": 1.0,
            # Down: the average of the eight averages. Back up: what came down, as it is.
            "squeeze.down.weight": 0.125,
            "squeeze.up.weight": 1.0,
            # Minus a quarter of the sum of the eight, which is minus two of them.
            "project.conv.weight": -0.25,
        },
    )

    output = block(channels_alike([0.25, 0.5], channels=4))

    # The expansion makes 1 and 2 of the cells, and SiLU 0.731 and 1.762.
    expanded = [silu(1.0), silu(2.0)]
    # The depthwise convolution adds those up to 2.493 in both cells, and SiLU makes 2.302.
    filtered = silu(expanded[0] + expanded[1])
    # The average of a channel is 2.302 as well. SiLU takes it to 2.093 and the sigmoid takes
    # that to 0.890, which every cell is multiplied by: 2.050.
    scaled = filtered * sigmoid(silu(filtered))
    assert output.shape == (1, 1, 2, 1)
    # The projection gives -4.099, and no SiLU follows it, which would make -0.067 of that.
    # Had the scaling come before the depthwise convolution, it would be -3.103. Without the
    # SiLU of the expansion it would be -5.356, and without that of the depthwise convolution
    # -4.532.
    assert values(output) == pytest.approx([-2.0 * scaled] * 2, abs=TOLERANCE)


def test_block_without_expansion_filters_its_input_directly() -> None:
    # The expanded width is the number of channels that come in, as in the first stage of the
    # network. Every channel holds -1 in one cell and 3 in the other, and the weights are all
    # alike, as in the test above.
    block = set_residual_by_hand(
        InvertedResidual(4, 1, expanded_channels=4, kernel_size=3, stride=1),
        {
            "depthwise.conv.weight": 1.0,
            # Down: the average of the four averages. Back up: what came down, as it is.
            "squeeze.down.weight": 0.25,
            "squeeze.up.weight": 1.0,
            # Minus a half of the sum of the four, which is minus two of them.
            "project.conv.weight": -0.5,
        },
    )

    output = block(channels_alike([-1.0, 3.0], channels=4))

    # The depthwise convolution adds the cells up to 2 as they came in. Had SiLU been at them
    # first, they would be -0.269 and 2.858 and add up to 2.589. SiLU then makes 1.762.
    filtered = silu(2.0)
    # SiLU takes the average, 1.762, to 1.503, and the sigmoid takes that to 0.818.
    scaled = filtered * sigmoid(silu(filtered))
    assert output.shape == (1, 1, 2, 1)
    # To three places, -2.882.
    assert values(output) == pytest.approx([-2.0 * scaled] * 2, abs=TOLERANCE)


def test_block_with_expansion_has_the_parameters_of_its_four_parts() -> None:
    # The second stage of the network: 16 channels in, 96 between, 24 out, a kernel of 3.
    block = InvertedResidual(16, 24, expanded_channels=96, kernel_size=3, stride=2)

    # The parameters under their full names, as a file of weights names them.
    parameters = dict(flattened_parameters(block))

    shapes = {name: array.shape for name, array in parameters.items()}
    assert shapes == {
        "expand.conv.weight": (96, 1, 1, 16),
        "expand.conv.bias": (96,),
        "depthwise.conv.weight": (96, 3, 3, 1),
        "depthwise.conv.bias": (96,),
        "squeeze.down.weight": (4, 1, 1, 96),
        "squeeze.down.bias": (4,),
        "squeeze.up.weight": (96, 1, 1, 4),
        "squeeze.up.bias": (96,),
        "project.conv.weight": (24, 1, 1, 96),
        "project.conv.bias": (24,),
    }


def test_block_without_expansion_has_no_parameters_of_an_expansion() -> None:
    # The first stage of the network: 32 channels in and between, 16 out, a kernel of 3.
    block = InvertedResidual(32, 16, expanded_channels=32, kernel_size=3, stride=1)

    # The parameters under their full names, as a file of weights names them.
    parameters = dict(flattened_parameters(block))

    # The other three parts are named as they are in a block that expands.
    shapes = {name: array.shape for name, array in parameters.items()}
    assert shapes == {
        "depthwise.conv.weight": (32, 3, 3, 1),
        "depthwise.conv.bias": (32,),
        "squeeze.down.weight": (8, 1, 1, 32),
        "squeeze.down.bias": (8,),
        "squeeze.up.weight": (32, 1, 1, 8),
        "squeeze.up.bias": (32,),
        "project.conv.weight": (16, 1, 1, 32),
        "project.conv.bias": (16,),
    }


@pytest.mark.parametrize(
    ("in_channels", "expanded_channels", "squeezed_channels"),
    [
        # A block of each of the seven stages of the network: the first of the first six,
        # and the only one of the last.
        (32, 32, 8),
        (16, 96, 4),
        (24, 144, 6),
        (40, 240, 10),
        (80, 480, 20),
        (112, 672, 28),
        (192, 1152, 48),
    ],
)
def test_squeezed_width_is_a_quarter_of_the_channels_that_come_into_the_block(
    in_channels: int, expanded_channels: int, squeezed_channels: int
) -> None:
    # The channels out and the kernel have no part in the width.
    block = InvertedResidual(in_channels, 8, expanded_channels=expanded_channels, kernel_size=3)

    parameters = dict(flattened_parameters(block))

    # The squeeze-and-excitation is handed the expanded width, not what came into the block.
    assert parameters["squeeze.down.weight"].shape == (squeezed_channels, 1, 1, expanded_channels)
    assert parameters["squeeze.up.weight"].shape == (expanded_channels, 1, 1, squeezed_channels)


# In the three tests below every weight is zero, so the convolutions hand on nothing of what
# they are given, and the bias of the last one is a half. What the block makes by itself is
# then a half in every cell of every channel, whatever it is given.


def test_input_is_added_when_the_stride_is_1_and_the_channels_are_as_many_out_as_in() -> None:
    block = set_residual_by_hand(
        InvertedResidual(4, 4, expanded_channels=8, kernel_size=3, stride=1),
        {"project.conv.bias": 0.5},
    )

    output = block(channels_alike([1.0, -2.0, 3.0, 4.0], channels=4))

    assert output.shape == (1, 1, 4, 4)
    # Each cell as it came in, plus the half, in all four of its channels. Neither of the
    # two is there alone.
    assert values(output) == pytest.approx(
        [*[1.5] * 4, *[-1.5] * 4, *[3.5] * 4, *[4.5] * 4], abs=TOLERANCE
    )


def test_input_is_not_added_when_the_stride_is_2() -> None:
    block = set_residual_by_hand(
        InvertedResidual(4, 4, expanded_channels=8, kernel_size=3, stride=2),
        {"project.conv.bias": 0.5},
    )

    output = block(channels_alike([1.0, -2.0, 3.0, 4.0], channels=4))

    # Two cells are left of the four, and each holds the half alone.
    assert output.shape == (1, 1, 2, 4)
    assert values(output) == pytest.approx([0.5] * 8, abs=TOLERANCE)


def test_input_is_not_added_when_the_channels_are_not_as_many_out_as_in() -> None:
    block = set_residual_by_hand(
        InvertedResidual(4, 8, expanded_channels=8, kernel_size=3, stride=1),
        {"project.conv.bias": 0.5},
    )

    output = block(channels_alike([1.0, -2.0, 3.0, 4.0], channels=4))

    assert output.shape == (1, 1, 4, 8)
    assert values(output) == pytest.approx([0.5] * 32, abs=TOLERANCE)


def test_inverted_residual_output_is_not_evaluated_when_the_block_is_called(
    is_evaluated: IsEvaluated,
) -> None:
    # A block that expands and adds its input, so that every step of it is taken.
    block = InvertedResidual(4, 4, expanded_channels=8, kernel_size=3, stride=1)
    given = channels_alike([1.0, 2.0], channels=4)

    output = block(given)

    assert not is_evaluated(output)
    assert not is_evaluated(given)


@pytest.mark.parametrize("count", [1, 3, 8])
def test_batch_of_patches_gives_an_embedding_of_1280_values_for_each_patch(count: int) -> None:
    network = EfficientNetB0()

    # The shape is known without any work being done.
    assert network(mx.zeros((count, HEIGHT, WIDTH))).shape == (count, 1280)


def test_patch_gives_the_same_embedding_alone_as_inside_a_batch_of_8() -> None:
    network, patches = network_and_patches(8)

    together = network(patches)
    alone = mx.concatenate([network(patches[place : place + 1]) for place in range(8)])

    tolerance = RELATIVE_TOLERANCE * largest(together)
    # The patches do not have one embedding between them, which would pass as well: those of
    # the first two are much further apart than the tolerance.
    assert largest(together[0] - together[1]) > 1000 * tolerance
    assert values(alone) == pytest.approx(values(together), abs=tolerance)


def test_stem_can_be_called_on_its_own() -> None:
    network = EfficientNetB0()

    # It is given the patches with their one channel, and halves the grid.
    assert network.stem(mx.zeros((2, HEIGHT, WIDTH, 1))).shape == (2, 64, 48, 32)


def test_stem_puts_what_its_convolution_gives_through_silu() -> None:
    # Every weight is 1 and there is no bias. A grid of one cell has nothing but zeros
    # around it, so its one window adds up to the cell itself, for each of the 32 channels.
    # Each item of the batch is such a grid.
    stem = set_by_hand(EfficientNetB0().stem, mx.ones((32, 3, 3, 1)), [0.0] * 32)
    cells = [-2.0, -1.0, 0.0, 1.0, 2.0]

    output = stem(mx.array(cells).reshape(5, 1, 1, 1))

    # To three places: -0.238, -0.269, 0, 0.731 and 1.762. A stem without SiLU would hand
    # the cells on as they are, and all but the 0 are a fifth or more from these.
    assert output.shape == (5, 1, 1, 32)
    assert values(output) == pytest.approx(
        [silu(cell) for cell in cells for _ in range(32)], abs=TOLERANCE
    )


@pytest.mark.parametrize(
    ("place", "before", "after"),
    [
        # The grid and the channels a block is given, and those it hands on. The first block
        # of a stage takes the channels to those of the stage, and in stages 2, 3, 4 and 6
        # it halves the grid as well. The later blocks of a stage keep both.
        # Stage 1.
        (0, (64, 48, 32), (64, 48, 16)),
        # Stage 2.
        (1, (64, 48, 16), (32, 24, 24)),
        (2, (32, 24, 24), (32, 24, 24)),
        # Stage 3.
        (3, (32, 24, 24), (16, 12, 40)),
        (4, (16, 12, 40), (16, 12, 40)),
        # Stage 4.
        (5, (16, 12, 40), (8, 6, 80)),
        (6, (8, 6, 80), (8, 6, 80)),
        (7, (8, 6, 80), (8, 6, 80)),
        # Stage 5.
        (8, (8, 6, 80), (8, 6, 112)),
        (9, (8, 6, 112), (8, 6, 112)),
        (10, (8, 6, 112), (8, 6, 112)),
        # Stage 6.
        (11, (8, 6, 112), (4, 3, 192)),
        (12, (4, 3, 192), (4, 3, 192)),
        (13, (4, 3, 192), (4, 3, 192)),
        (14, (4, 3, 192), (4, 3, 192)),
        # Stage 7.
        (15, (4, 3, 192), (4, 3, 320)),
    ],
)
def test_each_of_the_16_blocks_can_be_called_on_its_own(
    place: int, before: tuple[int, int, int], after: tuple[int, int, int]
) -> None:
    network = EfficientNetB0()

    assert network.blocks[place](mx.zeros((2, *before))).shape == (2, *after)


def test_head_can_be_called_on_its_own() -> None:
    network = EfficientNetB0()

    # It is given what the last block hands on, and keeps the grid.
    assert network.head(mx.zeros((2, 4, 3, 320))).shape == (2, 4, 3, 1280)


def test_head_puts_what_its_convolution_gives_through_silu() -> None:
    # Every weight is 1 and there is no bias. Only the first of the 320 channels of a cell
    # holds a number and the others hold 0, so the window of one cell adds up to that
    # number, for each of the 1280 channels. The grid is one row of such cells.
    head = set_by_hand(EfficientNetB0().head, mx.ones((1280, 1, 1, 320)), [0.0] * 1280)
    cells = [-2.0, -1.0, 0.0, 1.0, 2.0]
    given = mx.concatenate([mx.array(cells).reshape(1, 1, 5, 1), mx.zeros((1, 1, 5, 319))], axis=-1)

    output = head(given)

    # To three places: -0.238, -0.269, 0, 0.731 and 1.762. A head without SiLU would hand
    # the numbers on as they are, and all but the 0 are a fifth or more from these.
    assert output.shape == (1, 1, 5, 1280)
    assert values(output) == pytest.approx(
        [silu(cell) for cell in cells for _ in range(1280)], abs=TOLERANCE
    )


def test_parts_called_one_after_another_give_what_the_network_gives() -> None:
    network, patches = network_and_patches(2)

    # The stem is given the patches with an axis of one channel after the others.
    made = network.stem(mx.expand_dims(patches, -1))
    for block in network.blocks:
        made = block(made)
    embeddings = mx.mean(network.head(made), axis=(1, 2))

    # The steps are those of the network in the order of the network, so the two can differ
    # by the rounding at most.
    expected = network(patches)
    assert len(network.blocks) == 16
    assert embeddings.shape == (2, 1280)
    assert values(embeddings) == pytest.approx(
        values(expected), abs=RELATIVE_TOLERANCE * largest(expected)
    )


def test_network_has_3985964_values_and_so_ends_at_the_embedding() -> None:
    parameters = flattened_parameters(EfficientNetB0())

    # The model the network is a port of has 4,498,364 values in 164 arrays. Its last layer
    # makes 400 numbers of the 1280 of an embedding, one for each style, with 400 x 1280
    # weights and 400 biases. Without those two arrays, 3,985,964 values in 162 are left.
    assert len(PARAMETERS) == 162
    assert sum(math.prod(shape) for _, shape in PARAMETERS) == 3_985_964
    assert sum(array.size for _, array in parameters) == 3_985_964


def test_parameters_of_the_network_have_the_pinned_names_and_shapes() -> None:
    parameters = flattened_parameters(EfficientNetB0())

    assert [(name, array.shape) for name, array in parameters] == PARAMETERS


def test_nothing_is_evaluated_when_the_network_is_called(is_evaluated: IsEvaluated) -> None:
    network = EfficientNetB0()
    # Patches that do not hold their values yet, as those cut from a spectrogram do not.
    given = mx.zeros((2, HEIGHT, WIDTH)) + 0.0

    output = network(given)

    assert not is_evaluated(output)
    assert not is_evaluated(given)
    # The weights were drawn when the network was made, and are not worked out either.
    assert not any(is_evaluated(array) for _, array in flattened_parameters(network))


# The parameters of the network: the full name of each of its 162 arrays, as a file of
# weights names it, and its shape. They are in the order of the network.
#
# The list is written out in full, and not made by the code it tests, because files of
# weights are made to fit it and are loaded only if they do. A name or a shape that changes
# here is a change that every such file has to follow.
#
# `blocks.N` is block N of the sixteen, counted from 0 through all the stages. A block has
# its parts under `expand`, `depthwise`, `squeeze` and `project`, except that block 0, which
# does not widen its channels, has none under `expand`. The shape of a weight is (channels
# out, kernel height, kernel width, channels in to each one).
PARAMETERS: list[tuple[str, tuple[int, ...]]] = [
    ("stem.conv.weight", (32, 3, 3, 1)),
    ("stem.conv.bias", (32,)),
    # Block 0: stage 1, repeat 1.
    ("blocks.0.depthwise.conv.weight", (32, 3, 3, 1)),
    ("blocks.0.depthwise.conv.bias", (32,)),
    ("blocks.0.squeeze.down.weight", (8, 1, 1, 32)),
    ("blocks.0.squeeze.down.bias", (8,)),
    ("blocks.0.squeeze.up.weight", (32, 1, 1, 8)),
    ("blocks.0.squeeze.up.bias", (32,)),
    ("blocks.0.project.conv.weight", (16, 1, 1, 32)),
    ("blocks.0.project.conv.bias", (16,)),
    # Block 1: stage 2, repeat 1.
    ("blocks.1.expand.conv.weight", (96, 1, 1, 16)),
    ("blocks.1.expand.conv.bias", (96,)),
    ("blocks.1.depthwise.conv.weight", (96, 3, 3, 1)),
    ("blocks.1.depthwise.conv.bias", (96,)),
    ("blocks.1.squeeze.down.weight", (4, 1, 1, 96)),
    ("blocks.1.squeeze.down.bias", (4,)),
    ("blocks.1.squeeze.up.weight", (96, 1, 1, 4)),
    ("blocks.1.squeeze.up.bias", (96,)),
    ("blocks.1.project.conv.weight", (24, 1, 1, 96)),
    ("blocks.1.project.conv.bias", (24,)),
    # Block 2: stage 2, repeat 2.
    ("blocks.2.expand.conv.weight", (144, 1, 1, 24)),
    ("blocks.2.expand.conv.bias", (144,)),
    ("blocks.2.depthwise.conv.weight", (144, 3, 3, 1)),
    ("blocks.2.depthwise.conv.bias", (144,)),
    ("blocks.2.squeeze.down.weight", (6, 1, 1, 144)),
    ("blocks.2.squeeze.down.bias", (6,)),
    ("blocks.2.squeeze.up.weight", (144, 1, 1, 6)),
    ("blocks.2.squeeze.up.bias", (144,)),
    ("blocks.2.project.conv.weight", (24, 1, 1, 144)),
    ("blocks.2.project.conv.bias", (24,)),
    # Block 3: stage 3, repeat 1.
    ("blocks.3.expand.conv.weight", (144, 1, 1, 24)),
    ("blocks.3.expand.conv.bias", (144,)),
    ("blocks.3.depthwise.conv.weight", (144, 5, 5, 1)),
    ("blocks.3.depthwise.conv.bias", (144,)),
    ("blocks.3.squeeze.down.weight", (6, 1, 1, 144)),
    ("blocks.3.squeeze.down.bias", (6,)),
    ("blocks.3.squeeze.up.weight", (144, 1, 1, 6)),
    ("blocks.3.squeeze.up.bias", (144,)),
    ("blocks.3.project.conv.weight", (40, 1, 1, 144)),
    ("blocks.3.project.conv.bias", (40,)),
    # Block 4: stage 3, repeat 2.
    ("blocks.4.expand.conv.weight", (240, 1, 1, 40)),
    ("blocks.4.expand.conv.bias", (240,)),
    ("blocks.4.depthwise.conv.weight", (240, 5, 5, 1)),
    ("blocks.4.depthwise.conv.bias", (240,)),
    ("blocks.4.squeeze.down.weight", (10, 1, 1, 240)),
    ("blocks.4.squeeze.down.bias", (10,)),
    ("blocks.4.squeeze.up.weight", (240, 1, 1, 10)),
    ("blocks.4.squeeze.up.bias", (240,)),
    ("blocks.4.project.conv.weight", (40, 1, 1, 240)),
    ("blocks.4.project.conv.bias", (40,)),
    # Block 5: stage 4, repeat 1.
    ("blocks.5.expand.conv.weight", (240, 1, 1, 40)),
    ("blocks.5.expand.conv.bias", (240,)),
    ("blocks.5.depthwise.conv.weight", (240, 3, 3, 1)),
    ("blocks.5.depthwise.conv.bias", (240,)),
    ("blocks.5.squeeze.down.weight", (10, 1, 1, 240)),
    ("blocks.5.squeeze.down.bias", (10,)),
    ("blocks.5.squeeze.up.weight", (240, 1, 1, 10)),
    ("blocks.5.squeeze.up.bias", (240,)),
    ("blocks.5.project.conv.weight", (80, 1, 1, 240)),
    ("blocks.5.project.conv.bias", (80,)),
    # Block 6: stage 4, repeat 2.
    ("blocks.6.expand.conv.weight", (480, 1, 1, 80)),
    ("blocks.6.expand.conv.bias", (480,)),
    ("blocks.6.depthwise.conv.weight", (480, 3, 3, 1)),
    ("blocks.6.depthwise.conv.bias", (480,)),
    ("blocks.6.squeeze.down.weight", (20, 1, 1, 480)),
    ("blocks.6.squeeze.down.bias", (20,)),
    ("blocks.6.squeeze.up.weight", (480, 1, 1, 20)),
    ("blocks.6.squeeze.up.bias", (480,)),
    ("blocks.6.project.conv.weight", (80, 1, 1, 480)),
    ("blocks.6.project.conv.bias", (80,)),
    # Block 7: stage 4, repeat 3.
    ("blocks.7.expand.conv.weight", (480, 1, 1, 80)),
    ("blocks.7.expand.conv.bias", (480,)),
    ("blocks.7.depthwise.conv.weight", (480, 3, 3, 1)),
    ("blocks.7.depthwise.conv.bias", (480,)),
    ("blocks.7.squeeze.down.weight", (20, 1, 1, 480)),
    ("blocks.7.squeeze.down.bias", (20,)),
    ("blocks.7.squeeze.up.weight", (480, 1, 1, 20)),
    ("blocks.7.squeeze.up.bias", (480,)),
    ("blocks.7.project.conv.weight", (80, 1, 1, 480)),
    ("blocks.7.project.conv.bias", (80,)),
    # Block 8: stage 5, repeat 1.
    ("blocks.8.expand.conv.weight", (480, 1, 1, 80)),
    ("blocks.8.expand.conv.bias", (480,)),
    ("blocks.8.depthwise.conv.weight", (480, 5, 5, 1)),
    ("blocks.8.depthwise.conv.bias", (480,)),
    ("blocks.8.squeeze.down.weight", (20, 1, 1, 480)),
    ("blocks.8.squeeze.down.bias", (20,)),
    ("blocks.8.squeeze.up.weight", (480, 1, 1, 20)),
    ("blocks.8.squeeze.up.bias", (480,)),
    ("blocks.8.project.conv.weight", (112, 1, 1, 480)),
    ("blocks.8.project.conv.bias", (112,)),
    # Block 9: stage 5, repeat 2.
    ("blocks.9.expand.conv.weight", (672, 1, 1, 112)),
    ("blocks.9.expand.conv.bias", (672,)),
    ("blocks.9.depthwise.conv.weight", (672, 5, 5, 1)),
    ("blocks.9.depthwise.conv.bias", (672,)),
    ("blocks.9.squeeze.down.weight", (28, 1, 1, 672)),
    ("blocks.9.squeeze.down.bias", (28,)),
    ("blocks.9.squeeze.up.weight", (672, 1, 1, 28)),
    ("blocks.9.squeeze.up.bias", (672,)),
    ("blocks.9.project.conv.weight", (112, 1, 1, 672)),
    ("blocks.9.project.conv.bias", (112,)),
    # Block 10: stage 5, repeat 3.
    ("blocks.10.expand.conv.weight", (672, 1, 1, 112)),
    ("blocks.10.expand.conv.bias", (672,)),
    ("blocks.10.depthwise.conv.weight", (672, 5, 5, 1)),
    ("blocks.10.depthwise.conv.bias", (672,)),
    ("blocks.10.squeeze.down.weight", (28, 1, 1, 672)),
    ("blocks.10.squeeze.down.bias", (28,)),
    ("blocks.10.squeeze.up.weight", (672, 1, 1, 28)),
    ("blocks.10.squeeze.up.bias", (672,)),
    ("blocks.10.project.conv.weight", (112, 1, 1, 672)),
    ("blocks.10.project.conv.bias", (112,)),
    # Block 11: stage 6, repeat 1.
    ("blocks.11.expand.conv.weight", (672, 1, 1, 112)),
    ("blocks.11.expand.conv.bias", (672,)),
    ("blocks.11.depthwise.conv.weight", (672, 5, 5, 1)),
    ("blocks.11.depthwise.conv.bias", (672,)),
    ("blocks.11.squeeze.down.weight", (28, 1, 1, 672)),
    ("blocks.11.squeeze.down.bias", (28,)),
    ("blocks.11.squeeze.up.weight", (672, 1, 1, 28)),
    ("blocks.11.squeeze.up.bias", (672,)),
    ("blocks.11.project.conv.weight", (192, 1, 1, 672)),
    ("blocks.11.project.conv.bias", (192,)),
    # Block 12: stage 6, repeat 2.
    ("blocks.12.expand.conv.weight", (1152, 1, 1, 192)),
    ("blocks.12.expand.conv.bias", (1152,)),
    ("blocks.12.depthwise.conv.weight", (1152, 5, 5, 1)),
    ("blocks.12.depthwise.conv.bias", (1152,)),
    ("blocks.12.squeeze.down.weight", (48, 1, 1, 1152)),
    ("blocks.12.squeeze.down.bias", (48,)),
    ("blocks.12.squeeze.up.weight", (1152, 1, 1, 48)),
    ("blocks.12.squeeze.up.bias", (1152,)),
    ("blocks.12.project.conv.weight", (192, 1, 1, 1152)),
    ("blocks.12.project.conv.bias", (192,)),
    # Block 13: stage 6, repeat 3.
    ("blocks.13.expand.conv.weight", (1152, 1, 1, 192)),
    ("blocks.13.expand.conv.bias", (1152,)),
    ("blocks.13.depthwise.conv.weight", (1152, 5, 5, 1)),
    ("blocks.13.depthwise.conv.bias", (1152,)),
    ("blocks.13.squeeze.down.weight", (48, 1, 1, 1152)),
    ("blocks.13.squeeze.down.bias", (48,)),
    ("blocks.13.squeeze.up.weight", (1152, 1, 1, 48)),
    ("blocks.13.squeeze.up.bias", (1152,)),
    ("blocks.13.project.conv.weight", (192, 1, 1, 1152)),
    ("blocks.13.project.conv.bias", (192,)),
    # Block 14: stage 6, repeat 4.
    ("blocks.14.expand.conv.weight", (1152, 1, 1, 192)),
    ("blocks.14.expand.conv.bias", (1152,)),
    ("blocks.14.depthwise.conv.weight", (1152, 5, 5, 1)),
    ("blocks.14.depthwise.conv.bias", (1152,)),
    ("blocks.14.squeeze.down.weight", (48, 1, 1, 1152)),
    ("blocks.14.squeeze.down.bias", (48,)),
    ("blocks.14.squeeze.up.weight", (1152, 1, 1, 48)),
    ("blocks.14.squeeze.up.bias", (1152,)),
    ("blocks.14.project.conv.weight", (192, 1, 1, 1152)),
    ("blocks.14.project.conv.bias", (192,)),
    # Block 15: stage 7, repeat 1.
    ("blocks.15.expand.conv.weight", (1152, 1, 1, 192)),
    ("blocks.15.expand.conv.bias", (1152,)),
    ("blocks.15.depthwise.conv.weight", (1152, 3, 3, 1)),
    ("blocks.15.depthwise.conv.bias", (1152,)),
    ("blocks.15.squeeze.down.weight", (48, 1, 1, 1152)),
    ("blocks.15.squeeze.down.bias", (48,)),
    ("blocks.15.squeeze.up.weight", (1152, 1, 1, 48)),
    ("blocks.15.squeeze.up.bias", (1152,)),
    ("blocks.15.project.conv.weight", (320, 1, 1, 1152)),
    ("blocks.15.project.conv.bias", (320,)),
    ("head.conv.weight", (1280, 1, 1, 320)),
    ("head.conv.bias", (1280,)),
]
