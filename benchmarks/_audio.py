"""The audio files the benchmark measures with.

By default the benchmark makes its own files with ffmpeg: stereo pink noise from fixed seeds,
at fixed lengths, as MP3 and as AAC. Anyone can make the same set again, and no music is
needed. A folder of real tracks can be measured with instead.

Either way each file is recorded with its SHA-256, its format and its duration, so that a
report can say exactly what was measured. A generated file is also recorded under its name,
which says what it is. A real track is not: the names of someone's music are not for a
report that is published, so it gets a label for its place in the folder. The same recipe
gave the same bytes when it was run twice with one build of ffmpeg, but another version of
ffmpeg or of an encoder may encode differently: the hashes are what tells two sets of files
apart.

Nothing here starts a program but `run_program`. What runs ffmpeg and ffprobe is passed in,
so the rest can be tested without either.
"""

import hashlib
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

# What runs a program: it is given the argument list, starting with the name of the program,
# and returns what the program wrote to its standard output.
type Runner = Callable[[Sequence[str]], str]

# The formats of the generated files, by file extension, each with the ffmpeg encoder that
# writes it. AAC is written by the encoder ffmpeg has built in, into an MPEG-4 file.
_ENCODERS = {"mp3": "libmp3lame", "m4a": "aac"}

# The default set: a file of every length, in seconds, in every format, from every seed.
_LENGTHS = (120, 240, 360)
_SEEDS = (0, 1, 2, 3)

# Every generated file is at this sample rate, in hertz, and at this bit rate.
_SAMPLE_RATE = 44100
_BIT_RATE = "192k"

# The amplitude asked of the noise source. Pink noise at this setting peaks near a third of
# full scale: far from silence, and far from clipping.
_AMPLITUDE = 0.3

# The largest seed of a file whose two channel seeds ffmpeg still takes: at most 2**32 - 1.
_LARGEST_SEED = 2**31 - 1

# The extensions of the files taken from a folder of real tracks, compared in lower case.
_EXTENSIONS = frozenset({"aac", "aif", "aiff", "flac", "m4a", "mp3", "ogg", "opus", "wav"})

# The fewest digits the number in the label of a real track is written with.
_LABEL_DIGITS = 2


@dataclass(frozen=True)
class Recipe:
    """What decides a generated file: its seed, its length in seconds and its format.

    The format is the file extension, "mp3" or "m4a".
    """

    seed: int
    seconds: int
    format: str


@dataclass(frozen=True)
class AudioFile:
    """A file to measure with, and what a report says of it.

    The format is the file extension in lower case, and the duration is in seconds. For a
    generated file the duration is the length that was asked for, and the file is not asked.

    The name is what a report calls the file, and the only thing of its path that a report
    may hold. For a generated file it is the name of the file. For a real track it is a
    label, "track-01.flac" and so on: the place of the track among those of its folder,
    with the extension of its file.
    """

    path: Path
    sha256: str
    format: str
    seconds: float
    name: str


def default_set() -> list[Recipe]:
    """Give the recipes of the files the benchmark generates by default, in a fixed order."""
    return [
        Recipe(seed=seed, seconds=seconds, format=extension)
        for seconds in _LENGTHS
        for extension in _ENCODERS
        for seed in _SEEDS
    ]


def file_name(recipe: Recipe) -> str:
    """Give the name of the file a recipe is written to, which only the recipe decides."""
    return f"noise-seed{recipe.seed}-{recipe.seconds}s.{recipe.format}"


def ffmpeg_arguments(recipe: Recipe, output: Path) -> list[str]:
    """Give the argument list that has ffmpeg write the file of a recipe to a path.

    The two channels are two sources of pink noise, seeded with twice the seed of the recipe
    and with one more than that, so no two channels of files with different seeds share a
    seed. A file that is there already is written again. No metadata is written, and the
    muxer and the encoder are told to leave out what differs from run to run.

    Raises:
        ValueError: If the seed is negative or too large. ffmpeg takes a seed of -1 to mean
            one of its own choosing, and takes none above 2**32 - 1.
    """
    if not 0 <= recipe.seed <= _LARGEST_SEED:
        raise ValueError(f"the seed must be from 0 to {_LARGEST_SEED}, not {recipe.seed}")
    left, right = (
        f"anoisesrc=color=pink:seed={seed}:sample_rate={_SAMPLE_RATE}"
        f":amplitude={_AMPLITUDE}:duration={recipe.seconds}"
        for seed in (2 * recipe.seed, 2 * recipe.seed + 1)
    )
    return [
        *("ffmpeg", "-nostdin", "-loglevel", "error", "-y"),
        *("-f", "lavfi", "-i", left),
        *("-f", "lavfi", "-i", right),
        *("-filter_complex", "[0:a][1:a]join=inputs=2:channel_layout=stereo[a]"),
        *("-map", "[a]"),
        *("-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact"),
        *("-c:a", _ENCODERS[recipe.format], "-b:a", _BIT_RATE),
        str(output),
    ]


def ffprobe_arguments(path: Path) -> list[str]:
    """Give the argument list that has ffprobe print the duration of a file, in seconds."""
    return [
        *("ffprobe", "-v", "error"),
        *("-show_entries", "format=duration"),
        *("-of", "default=noprint_wrappers=1:nokey=1"),
        str(path),
    ]


def run_program(arguments: Sequence[str]) -> str:
    """Run a program to its end, and give what it wrote to its standard output.

    The program is looked for on the `PATH` by its name, the first argument. What it writes
    to its standard error is not kept, so it shows where the benchmark was started.

    Raises:
        FileNotFoundError: If there is no such program.
        subprocess.CalledProcessError: If the program fails.
    """
    return subprocess.run(arguments, check=True, stdout=subprocess.PIPE, text=True).stdout


def generate(
    recipes: Sequence[Recipe], folder: Path, *, run: Runner = run_program
) -> list[AudioFile]:
    """Write the file of every recipe into a folder, and give the record of each, in order.

    The folder is made if need be. Every file is written, also one that is there already.
    """
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for recipe in recipes:
        path = folder / file_name(recipe)
        run(ffmpeg_arguments(recipe, path))
        files.append(
            AudioFile(path, sha256_of(path), recipe.format, float(recipe.seconds), path.name)
        )
    return files


def describe_folder(folder: Path, *, run: Runner = run_program) -> list[AudioFile]:
    """Give the record of every audio file of a folder of real tracks, in sorted order.

    The files taken are those directly inside the folder whose extension, in any case, is one
    of aac, aif, aiff, flac, m4a, mp3, ogg, opus and wav. The duration of each is asked of
    ffprobe.

    Each is recorded under a label in place of its name: "track-" and its place in that
    order, counted from 1, then the extension of the file as it is. The places are written
    with as many digits as the last of them has, and with two at least.
    """
    paths = [
        path
        for path in sorted(folder.iterdir())
        if path.suffix[1:].lower() in _EXTENSIONS and path.is_file()
    ]
    digits = max(_LABEL_DIGITS, len(str(len(paths))))
    return [
        AudioFile(
            path,
            sha256_of(path),
            path.suffix[1:].lower(),
            float(run(ffprobe_arguments(path))),
            f"track-{place:0{digits}}{path.suffix}",
        )
        for place, path in enumerate(paths, start=1)
    ]


def sha256_of(path: Path) -> str:
    """Give the SHA-256 of what a file holds, as hexadecimal digits."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
