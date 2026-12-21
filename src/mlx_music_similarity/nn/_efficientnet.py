"""The building blocks of an EfficientNet, and EfficientNet-B0 made of them.

The network here is the one whose weights have had their normalisation merged into the
convolutions before them. So no block has a normalisation layer, and every convolution has
a bias, which holds what the merging left over.

Arrays are laid out as (batch, height, width, channels).
"""

from typing import NamedTuple, Self

import mlx.core as mx
import mlx.nn as nn


class ConvActivation(nn.Module):
    """A convolution with a bias, followed by SiLU unless that is switched off.

    The kernel is square, and the grid is padded with zeros by (kernel_size - 1) / 2 cells
    on each of its four sides. So a window is centred on a cell: with a stride of 1 on every
    cell, which keeps the size of the grid, and with a stride of 2 on every other one, from
    the first, which halves a size that is even.

    SiLU takes a value x to x * sigmoid(x).

    The parameters are those of the convolution: `conv.weight`, of shape (out_channels,
    kernel_size, kernel_size, in_channels / groups), and `conv.bias`, of shape
    (out_channels,).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        """Make the block, with a weight drawn at random and a bias of zero.

        Args:
            in_channels: The number of channels of an input.
            out_channels: The number of channels of an output.
            kernel_size: The height of the kernel, which is also its width. An odd number.
            stride: The number of cells from the centre of one window to the next, down
                and across.
            groups: The number of equal parts the channels are split into, each part of
                the output being made from one part of the input. It divides both numbers
                of channels.
            activation: Whether SiLU follows the convolution.
        """
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=(kernel_size - 1) // 2,
            groups=groups,
        )
        self.activation = activation

    @classmethod
    def depthwise(cls, channels: int, *, kernel_size: int, stride: int = 1) -> Self:
        """Make a block that filters each channel by itself, followed by SiLU.

        Channel c of an output is made from channel c of the input and from no other, so
        there are as many channels after the block as before it.

        Args:
            channels: The number of channels of an input, and of an output.
            kernel_size: The height of the kernel, which is also its width. An odd number.
            stride: The number of cells from the centre of one window to the next, down
                and across.
        """
        return cls(channels, channels, kernel_size=kernel_size, stride=stride, groups=channels)

    def __call__(self, x: mx.array) -> mx.array:
        """Return what the block makes of a batch of grids.

        Nothing is evaluated here: the result is worked out when the caller asks for it.

        Args:
            x: An array of shape (batch, height, width, in_channels).

        Returns:
            An array of shape (batch, height after, width after, out_channels). A size after
            is 1 + (size - 1) // stride.
        """
        # MLX does not declare what calling a layer returns, so it is stated here.
        y: mx.array = self.conv(x)
        return y * mx.sigmoid(y) if self.activation else y


class SqueezeExcitation(nn.Module):
    """Squeeze-and-excitation: each channel multiplied by a number worked out from all of them.

    The average of a channel over the grid stands for the channel. A convolution with a
    kernel of one cell takes the averages down to fewer numbers, and SiLU follows it. A
    second one takes those back up to a number for each channel, and the sigmoid, which
    takes a value x to 1 / (1 + exp(-x)), puts each between 0 and 1. Every cell of a channel
    is multiplied by the number of that channel. Each item of a batch has numbers of its
    own.

    The parameters are those of the two convolutions: `down.weight`, of shape
    (squeezed_channels, 1, 1, channels), `down.bias`, of shape (squeezed_channels,),
    `up.weight`, of shape (channels, 1, 1, squeezed_channels), and `up.bias`, of shape
    (channels,).
    """

    def __init__(self, channels: int, *, squeezed_channels: int) -> None:
        """Make the block, with weights drawn at random and biases of zero.

        Args:
            channels: The number of channels of an input, and of an output.
            squeezed_channels: The number of channels between the two convolutions. It is
                not worked out from `channels`, since a network may set it by something the
                block is not told.
        """
        super().__init__()
        self.down = nn.Conv2d(channels, squeezed_channels, 1)
        self.up = nn.Conv2d(squeezed_channels, channels, 1)

    def __call__(self, x: mx.array) -> mx.array:
        """Return a batch of grids with each channel of each item multiplied by its number.

        Nothing is evaluated here: the result is worked out when the caller asks for it.

        Args:
            x: An array of shape (batch, height, width, channels).

        Returns:
            An array of the shape of `x`.
        """
        # The two axes of the grid are kept, of size 1, so that the convolutions can be
        # given the averages and the numbers they end as line up with the channels of `x`.
        averages = mx.mean(x, axis=(1, 2), keepdims=True)
        # MLX does not declare what calling a layer returns, so it is stated here.
        squeezed: mx.array = self.down(averages)
        widened: mx.array = self.up(squeezed * mx.sigmoid(squeezed))
        return x * mx.sigmoid(widened)


class InvertedResidual(nn.Module):
    """An inverted-residual block: channels widened, filtered, scaled and narrowed again.

    Four parts follow one another:

    - `expand`, a convolution with a kernel of one cell and SiLU, which widens the channels
      of the input to the expanded width. A block whose expanded width is the number of its
      input channels has no such part, and the next one is given the input as it is.
    - `depthwise`, a convolution that filters each channel by itself, with SiLU. The kernel
      size and the stride of the block are its own.
    - `squeeze`, squeeze-and-excitation, squeezed to a quarter of the input channels of the
      block.
    - `project`, a convolution with a kernel of one cell and no activation, which narrows
      the channels to those of the output.

    A block with a stride of 1 and as many channels out as in adds its input to what the
    four parts made of it. No other block does.

    The parameters are those of the parts, each under the name of its part: `expand.conv.weight`
    for one. A block without the first part has no parameters under `expand`, and those of
    the other parts are named as in any block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        expanded_channels: int,
        kernel_size: int,
        stride: int = 1,
    ) -> None:
        """Make the block, with weights drawn at random and biases of zero.

        Args:
            in_channels: The number of channels of an input. A multiple of 4.
            out_channels: The number of channels of an output.
            expanded_channels: The number of channels between the first part and the last.
                Equal to `in_channels` for a block that does not expand.
            kernel_size: The height of the kernel of the depthwise convolution, which is
                also its width. An odd number.
            stride: The number of cells from the centre of one window of the depthwise
                convolution to the next, down and across.
        """
        super().__init__()
        self.expand = (
            ConvActivation(in_channels, expanded_channels, kernel_size=1)
            if expanded_channels != in_channels
            else None
        )
        self.depthwise = ConvActivation.depthwise(
            expanded_channels, kernel_size=kernel_size, stride=stride
        )
        self.squeeze = SqueezeExcitation(expanded_channels, squeezed_channels=in_channels // 4)
        self.project = ConvActivation(
            expanded_channels, out_channels, kernel_size=1, activation=False
        )
        self.adds_input = stride == 1 and in_channels == out_channels

    def __call__(self, x: mx.array) -> mx.array:
        """Return what the block makes of a batch of grids.

        Nothing is evaluated here: the result is worked out when the caller asks for it.

        Args:
            x: An array of shape (batch, height, width, in_channels).

        Returns:
            An array of shape (batch, height after, width after, out_channels). A size after
            is 1 + (size - 1) // stride.
        """
        expanded = x if self.expand is None else self.expand(x)
        made = self.project(self.squeeze(self.depthwise(expanded)))
        return x + made if self.adds_input else made


class _Stage(NamedTuple):
    """A run of inverted-residual blocks that are alike but for the first.

    The first block takes the channels it is given to `out_channels` and has the stride of
    the stage. The later ones keep the channels and have a stride of 1. Every block widens
    to `expansion` times the channels that come into it, so the first block of a stage may
    widen to another number than the later ones do.
    """

    kernel_size: int
    stride: int
    expansion: int
    out_channels: int
    repeats: int


# EfficientNet-B0. The stem hands the first stage 32 channels, and the head widens the 320
# channels of the last stage to those of the embedding. Between them are the seven stages,
# a row for each. Their blocks widen to 32 channels in the first stage, then to 96 and 144,
# to 144 and 240, to 240 and 480, to 480 and 672, to 672 and 1152, and to 1152 in the last:
# where there are two numbers, the first is for the first block of the stage.
_STEM_CHANNELS = 32
_STAGES = (
    _Stage(kernel_size=3, stride=1, expansion=1, out_channels=16, repeats=1),
    _Stage(kernel_size=3, stride=2, expansion=6, out_channels=24, repeats=2),
    _Stage(kernel_size=5, stride=2, expansion=6, out_channels=40, repeats=2),
    _Stage(kernel_size=3, stride=2, expansion=6, out_channels=80, repeats=3),
    _Stage(kernel_size=5, stride=1, expansion=6, out_channels=112, repeats=3),
    _Stage(kernel_size=5, stride=2, expansion=6, out_channels=192, repeats=4),
    _Stage(kernel_size=3, stride=1, expansion=6, out_channels=320, repeats=1),
)
_EMBEDDING_SIZE = 1280


class EfficientNetB0(nn.Module):
    """EfficientNet-B0 as far as its embedding: 1280 numbers for a patch of a spectrogram.

    Three parts follow one another, and each can be called by itself:

    - `stem`, a convolution with a kernel of 3 by 3, a stride of 2 and SiLU, which makes 32
      channels of the one channel of a patch.
    - `blocks`, a list of the sixteen inverted-residual blocks of the seven stages, in the
      order in which they are called. Stage by stage there are 1, 2, 2, 3, 3, 4 and 1 of
      them, so the blocks of the stages start at places 0, 1, 3, 5, 8, 11 and 15 of the list.
    - `head`, a convolution with a kernel of one cell and SiLU, which widens the 320
      channels of the last block to 1280.

    The average of each channel of the head over the grid is the embedding. The layer that
    makes the probabilities of styles from an embedding is not part of the network.

    The parameters are those of the parts: `stem.conv.weight` and `head.conv.weight` for
    two, and those of block N of the list under `blocks.N`, as in
    `blocks.3.project.conv.bias`. There are 3,985,964 values in 162 arrays.
    """

    def __init__(self) -> None:
        """Make the network, with weights drawn at random and biases of zero."""
        super().__init__()
        self.stem = ConvActivation(1, _STEM_CHANNELS, kernel_size=3, stride=2)
        self.blocks: list[InvertedResidual] = []
        channels = _STEM_CHANNELS
        for stage in _STAGES:
            for repeat in range(stage.repeats):
                self.blocks.append(
                    InvertedResidual(
                        channels,
                        stage.out_channels,
                        expanded_channels=channels * stage.expansion,
                        kernel_size=stage.kernel_size,
                        stride=stage.stride if repeat == 0 else 1,
                    )
                )
                channels = stage.out_channels
        self.head = ConvActivation(channels, _EMBEDDING_SIZE, kernel_size=1)

    def __call__(self, patches: mx.array) -> mx.array:
        """Return the embedding of each patch of a batch.

        Nothing is evaluated here: the result is worked out when the caller asks for it.

        Args:
            patches: An array of shape (batch, 128, 96): for each patch 128 frames of 96
                bands. It has no axis for channels, which is added here.

        Returns:
            An array of shape (batch, 1280).
        """
        grids = self.stem(mx.expand_dims(patches, -1))
        for block in self.blocks:
            grids = block(grids)
        return mx.mean(self.head(grids), axis=(1, 2))
