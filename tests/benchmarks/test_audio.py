"""The audio the benchmark measures with: the files it generates, and a folder of real tracks.

No program is started here. Where the benchmark would run ffmpeg to write a file, or ffprobe
to ask how long a file is, the test passes a stand-in that keeps the argument lists it was
given. The stand-in for ffmpeg writes a few bytes where the file was to be written, so that
there is something to hash.
"""

import hashlib
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import pytest

from benchmarks._audio import (
    AudioFile,
    Recipe,
    default_set,
    describe_folder,
    ffmpeg_arguments,
    ffprobe_arguments,
    file_name,
    generate,
)

# A file to generate that is not in the default set, and where it is asked to be written.
RECIPE = Recipe(seed=5, seconds=7, format="mp3")
OUTPUT = Path("some folder") / "out.mp3"


class Encoder:
    """Stands in for ffmpeg: writes a file where the last argument says, and keeps the calls."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, arguments: Sequence[str]) -> str:
        self.calls.append(list(arguments))
        Path(arguments[-1]).write_bytes(self.content(arguments))
        return ""

    @staticmethod
    def content(arguments: Sequence[str]) -> bytes:
        """What the stand-in writes for a call: bytes that differ from one call to another."""
        return "\n".join(arguments).encode()


class Prober:
    """Stands in for ffprobe: answers with the duration it has for the file, and keeps the calls."""

    def __init__(self, durations: dict[str, str]) -> None:
        self.durations = durations
        self.calls: list[list[str]] = []

    def __call__(self, arguments: Sequence[str]) -> str:
        self.calls.append(list(arguments))
        return self.durations[Path(arguments[-1]).name]


def test_the_arguments_for_a_file_are_the_same_on_every_call() -> None:
    assert ffmpeg_arguments(RECIPE, OUTPUT) == ffmpeg_arguments(RECIPE, OUTPUT)


def test_the_arguments_are_built_from_the_seed_the_length_and_the_format() -> None:
    # The two channels are two sources of pink noise, seeded 2 * 5 and 2 * 5 + 1.
    assert ffmpeg_arguments(RECIPE, OUTPUT) == [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "anoisesrc=color=pink:seed=10:sample_rate=44100:amplitude=0.3:duration=7",
        "-f",
        "lavfi",
        "-i",
        "anoisesrc=color=pink:seed=11:sample_rate=44100:amplitude=0.3:duration=7",
        "-filter_complex",
        "[0:a][1:a]join=inputs=2:channel_layout=stereo[a]",
        "-map",
        "[a]",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "192k",
        "some folder/out.mp3",
    ]


def test_an_m4a_file_is_encoded_with_the_aac_encoder_of_ffmpeg() -> None:
    arguments = ffmpeg_arguments(Recipe(seed=5, seconds=7, format="m4a"), OUTPUT)

    assert arguments[arguments.index("-c:a") + 1] == "aac"


def test_files_with_different_seeds_share_no_channel() -> None:
    # The files are alike in all but their seeds, so two sources that differ differ in seed.
    sources = [
        argument
        for seed in range(4)
        for argument in ffmpeg_arguments(Recipe(seed=seed, seconds=7, format="mp3"), OUTPUT)
        if argument.startswith("anoisesrc")
    ]

    assert len(set(sources)) == len(sources) == 8


@pytest.mark.parametrize("seed", [-1, 2**31])
def test_a_seed_that_ffmpeg_would_not_take_as_it_is_is_refused(seed: int) -> None:
    # ffmpeg reads a seed of -1 as "pick one", and takes none above 2**32 - 1.
    with pytest.raises(ValueError, match="seed"):
        ffmpeg_arguments(Recipe(seed=seed, seconds=7, format="mp3"), OUTPUT)


def test_the_name_of_a_file_is_fixed_by_its_seed_length_and_format() -> None:
    assert file_name(Recipe(seed=5, seconds=7, format="m4a")) == "noise-seed5-7s.m4a"


def test_the_default_set_covers_mp3_and_aac_at_fixed_lengths() -> None:
    covered = {(recipe.format, recipe.seconds) for recipe in default_set()}

    assert covered == set(product(["mp3", "m4a"], [120, 240, 360]))


def test_the_default_set_has_four_seeds_of_every_length_and_format() -> None:
    recipes = default_set()

    assert len(recipes) == len(set(recipes)) == 24
    assert {recipe.seed for recipe in recipes} == {0, 1, 2, 3}


def test_the_default_set_is_the_same_on_every_call() -> None:
    assert default_set() == default_set()


def test_generating_runs_the_command_of_each_file_once_into_the_folder(tmp_path: Path) -> None:
    recipes = [RECIPE, Recipe(seed=6, seconds=8, format="m4a")]
    encoder = Encoder()

    generate(recipes, tmp_path, run=encoder)

    assert encoder.calls == [
        ffmpeg_arguments(recipe, tmp_path / file_name(recipe)) for recipe in recipes
    ]


def test_generating_makes_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "bench" / "audio"

    generate([RECIPE], folder, run=Encoder())

    assert [path.name for path in folder.iterdir()] == [file_name(RECIPE)]


def test_a_generated_file_is_recorded_with_the_hash_of_what_was_written(tmp_path: Path) -> None:
    encoder = Encoder()

    [record] = generate([RECIPE], tmp_path, run=encoder)

    assert record.sha256 == hashlib.sha256(Encoder.content(encoder.calls[0])).hexdigest()


def test_a_generated_file_is_recorded_with_the_format_and_length_asked_for(tmp_path: Path) -> None:
    path = tmp_path / file_name(RECIPE)

    [record] = generate([RECIPE], tmp_path, run=Encoder())

    assert (record.path, record.format, record.seconds) == (path, "mp3", 7.0)


def test_a_generated_file_is_recorded_under_its_own_name(tmp_path: Path) -> None:
    [record] = generate([RECIPE], tmp_path, run=Encoder())

    assert record.name == "noise-seed5-7s.mp3"


def test_a_folder_of_real_tracks_gives_its_audio_files_in_sorted_order(tmp_path: Path) -> None:
    for name in ["b.flac", "notes.txt", "a.mp3", "C.M4A"]:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "album.mp3").mkdir()
    (tmp_path / "album.mp3" / "inside.mp3").write_bytes(b"")
    prober = Prober({"C.M4A": "1.0\n", "a.mp3": "1.0\n", "b.flac": "1.0\n"})

    records = describe_folder(tmp_path, run=prober)

    assert [record.path for record in records] == [
        tmp_path / "C.M4A",
        tmp_path / "a.mp3",
        tmp_path / "b.flac",
    ]


def test_a_real_track_is_recorded_with_its_hash_format_and_duration(tmp_path: Path) -> None:
    (tmp_path / "Track.MP3").write_bytes(b"not really audio")

    records = describe_folder(tmp_path, run=Prober({"Track.MP3": "181.456700\n"}))

    assert records == [
        AudioFile(
            path=tmp_path / "Track.MP3",
            sha256=hashlib.sha256(b"not really audio").hexdigest(),
            format="mp3",
            seconds=181.4567,
            name="track-01.MP3",
        )
    ]


def test_a_real_track_is_recorded_under_its_place_in_the_folder_and_not_under_its_name(
    tmp_path: Path,
) -> None:
    for name in ["b.flac", "notes.txt", "a.mp3", "C.M4A"]:
        (tmp_path / name).write_bytes(b"")
    prober = Prober({"C.M4A": "1.0\n", "a.mp3": "1.0\n", "b.flac": "1.0\n"})

    records = describe_folder(tmp_path, run=prober)

    assert [record.name for record in records] == ["track-01.M4A", "track-02.mp3", "track-03.flac"]


def test_the_labels_of_a_hundred_real_tracks_all_have_three_digits(tmp_path: Path) -> None:
    names = [f"song {number:03}.mp3" for number in range(100)]
    for name in names:
        (tmp_path / name).write_bytes(b"")

    records = describe_folder(tmp_path, run=Prober(dict.fromkeys(names, "1.0\n")))

    assert [records[0].name, records[9].name, records[99].name] == [
        "track-001.mp3",
        "track-010.mp3",
        "track-100.mp3",
    ]


def test_the_duration_of_each_real_track_is_asked_of_ffprobe(tmp_path: Path) -> None:
    for name in ["a.mp3", "b.flac"]:
        (tmp_path / name).write_bytes(b"")
    prober = Prober({"a.mp3": "1.0\n", "b.flac": "2.0\n"})

    describe_folder(tmp_path, run=prober)

    assert prober.calls == [
        ffprobe_arguments(tmp_path / "a.mp3"),
        ffprobe_arguments(tmp_path / "b.flac"),
    ]
