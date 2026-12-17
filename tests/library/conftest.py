"""Helpers shared by the tests of the library.

A test names a helper as one of its arguments and is given it. A helper that is a function
is a fixture whose value is that function, which the test then calls.

The helpers come in five groups, in this order:

- The working folder, which every test of the library is put in without naming anything:
  a temporary folder of its own. So the tests and the builders write their paths relative
  to it.
- Stand-ins, which replace something the library relies on, so that no test depends on
  file modes, on a write that really fails, or on a program that decodes audio.
- Builders, which make a library or give its tracks vectors.
- Readers, which return what a library, a report or a search result holds.
- Checks, which assert something about a library or a search result.
"""

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_music_similarity import AddReport, Library, Match, SetPathsReport
from mlx_music_similarity._mlx import load_safetensors
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.library._tracks import TrackState
from mlx_music_similarity.pipeline._runner import Decoder

# A score is worked out in float32, whose rounding is more than ten times finer than this.
TOLERANCE = 1e-6


# The working folder.


@pytest.fixture(autouse=True)
def working_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Have every test of the library work in a temporary folder of its own, which is empty.

    A test file whose tests need something in the folder has a fixture that puts it there.
    """
    monkeypatch.chdir(tmp_path)


# Stand-ins.


@pytest.fixture
def make_every_folder_unwritable(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Give a switch that makes every folder count as closed to writing once it is called.

    It replaces the check on whether a file may be put in a folder, so that no test depends
    on file modes.
    """

    def switch() -> None:
        monkeypatch.setattr(
            "mlx_music_similarity.library._library._is_writable", lambda folder: False
        )

    return switch


@pytest.fixture
def cut_the_write_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the step that writes the arrays leave half a file behind and then fail."""

    def fail(file: Path, arrays: dict[str, mx.array], metadata: dict[str, str]) -> None:
        Path(file).write_bytes(b"half a file")
        raise OSError("the write was cut short")

    monkeypatch.setattr(mx, "save_safetensors", fail)


class StandInDecoder:
    """A stand-in for decoding with ffmpeg, which gives each file what a test chose for it.

    Attributes:
        decoded: The path of each call, added as the call is made.
    """

    def __init__(self, outcomes: Mapping[str, list[float] | Exception]) -> None:
        self._outcomes = dict(outcomes)
        self.decoded: list[Path] = []

    def __call__(self, path: Path, spec: AudioSpec) -> mx.array:
        """Return the samples chosen for the file at `path`, or raise the error chosen for it."""
        self.decoded.append(path)
        outcome = self._outcomes[path.name]
        if isinstance(outcome, Exception):
            raise outcome
        return mx.array(outcome)

    def stop(self) -> None:
        """Do nothing. A call here is over in a moment, so there is none to end."""


@pytest.fixture
def decode_as(
    monkeypatch: pytest.MonkeyPatch, put_ffmpeg_at: Callable[[str | None], None]
) -> Callable[[Mapping[str, list[float] | Exception]], list[Path]]:
    """Give a function that puts a stand-in where the library has its tracks decoded.

    It takes what decoding gives for each file, under the name of the file without its
    folder: the samples of the track, or the error to raise for it. From then on, until the
    test ends, an analysis starts no program. Each track gets what was chosen for its file,
    and a file that was not named ends the analysis with a `KeyError`. Calling the function
    again puts a new stand-in in place of the last.

    It returns a list that the path of a track is added to each time the stand-in is asked
    to decode it, so that a test can see which tracks were decoded, and from where. With one
    worker the paths are in the order the tracks were decoded in.

    An analysis looks for ffmpeg before it decodes anything, so the function also makes
    ffmpeg count as installed. A test that wants it missing says so with `put_ffmpeg_at`
    after calling this.
    """

    def decode_as(outcomes: Mapping[str, list[float] | Exception]) -> list[Path]:
        decoder = StandInDecoder(outcomes)
        stand_in: Decoder = decoder
        monkeypatch.setattr("mlx_music_similarity.library._library._decoder", stand_in)
        put_ffmpeg_at("/stand-in/bin/ffmpeg")
        return decoder.decoded

    return decode_as


# Builders.


@pytest.fixture
def library_of() -> Callable[[Iterable[str | int]], Library]:
    """Give a function that returns a library with a pending track for each key given.

    The tracks are in the order of the keys. Each gets a file of its own, made in the
    working folder: `0.flac` for the first, and so on.
    """

    def library_of(keys: Iterable[str | int]) -> Library:
        library = Library()
        for number, key in enumerate(keys):
            path = Path(f"{number}.flac")
            path.touch()
            library.add_track(path, key=key)
        return library

    return library_of


@pytest.fixture
def attach() -> Callable[[Library, Mapping[str | int, list[float]]], None]:
    """Give a function that stands in for analysis, for a test that wants to choose the vectors.

    It gives each track named its vector, in the order of the mapping, through the
    library's internal method for that. No method and no audio come into it.
    """

    def attach(library: Library, vectors: Mapping[str | int, list[float]]) -> None:
        for key, vector in vectors.items():
            library._attach_vector(key, mx.array(vector))

    return attach


@pytest.fixture
def rewritten() -> Callable[[Path, Mapping[str, str]], Path]:
    """Give a function that copies a library file with some header entries replaced.

    It returns the copy, which it puts beside the file. The arrays of the copy, and the
    header entries that are not replaced, are those of the file.
    """

    def rewritten(source: Path, header: Mapping[str, str]) -> Path:
        arrays, metadata = load_safetensors(source)
        target = source.with_name("rewritten.safetensors")
        mx.save_safetensors(str(target), arrays, {**metadata, **header})
        return target

    return rewritten


# Readers.


@pytest.fixture
def tracks() -> Callable[[Library], list[tuple[str | int, Path, TrackState]]]:
    """Give a function that returns the key, path and state of every track of a library.

    It reads the library's table, since nothing public lists the states.
    """

    def tracks(library: Library) -> list[tuple[str | int, Path, TrackState]]:
        return [(track.key, track.path, track.state) for track in library._tracks]

    return tracks


@pytest.fixture
def kinds() -> Callable[[AddReport | SetPathsReport], dict[str | int, type[Exception]]]:
    """Give a function that returns the type of each error in a report, under its key."""

    def kinds(report: AddReport | SetPathsReport) -> dict[str | int, type[Exception]]:
        return {key: type(error) for key, error in report.failed.items()}

    return kinds


@pytest.fixture
def keys_of() -> Callable[[list[Match]], list[str | int]]:
    """Give a function that returns the keys of some matches, in the order they came in."""

    def keys_of(matches: list[Match]) -> list[str | int]:
        return [match.key for match in matches]

    return keys_of


@pytest.fixture
def stored_rows() -> Callable[[Library], int]:
    """Give a function that counts the rows of a library's vector store, the dead ones too.

    The count only goes down when the store is compacted, which cannot be seen from
    outside the library.
    """

    def stored_rows(library: Library) -> int:
        store = library._store
        assert store is not None
        return len(store)

    return stored_rows


# Checks.


@pytest.fixture
def check_matches() -> Callable[[list[Match], list[str | int], list[float]], None]:
    """Give a check that some matches are for given keys, in order, with given scores."""

    def check_matches(matches: list[Match], keys: list[str | int], scores: list[float]) -> None:
        assert [match.key for match in matches] == keys
        assert [match.score for match in matches] == pytest.approx(scores, abs=TOLERANCE)

    return check_matches


@pytest.fixture
def check_bookkeeping() -> Callable[[Library], None]:
    """Give a check that a library's tracks and vector store agree on who has which row.

    A track has a row exactly when it is analysed. Its row is live and leads back to it,
    and no other row is live or leads to a track.
    """

    def check_bookkeeping(library: Library) -> None:
        store = library._store
        assert store is not None
        table = library._tracks
        held: list[int] = []
        for track in table:
            if track.row is None:
                assert track.state is TrackState.PENDING
            else:
                assert track.state is TrackState.ANALYSED
                assert table.by_row(track.row) is track
                held.append(track.row)
        # The table lists the rows it can find a track by, so a row left behind would show.
        assert table.rows() == held
        assert sorted(held) == [row for row in range(len(store)) if store.is_live(row)]

    return check_bookkeeping
