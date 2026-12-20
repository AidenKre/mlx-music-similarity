"""Helpers shared by all the tests.

Test files cannot import from one another, so what they share is handed out by pytest: a
test names a helper as one of its arguments and is given it. A helper that is a function is
a fixture whose value is that function, which the test then calls.

Helpers that only the tests of one folder need are in the `conftest.py` of that folder.

The helpers come in five groups, in this order:

- The cache folder, which every test is given without naming anything: a folder of its own
  inside its temporary folder. So nothing a test does can reach the cache of the user. With
  it comes a way to put a file of a method into that folder by hand.
- Stand-ins, which replace something the package relies on, so that no test depends on file
  modes, on what is installed on the machine, on a program that decodes audio, or on the
  network. One of them every test is given without naming anything: it fails a test that is
  about to use the network.
- Readers, which tell a test something about a value that the value does not show by itself.
- Methods, which give an analysis method that needs no model, the means to register one, a
  way to have something called at the start of one of its steps, a record of which files
  were looked at to see whether a method can be used, and weights for the method that does
  need a model.
- Threads, which let a test make a call on a thread of its own.
"""

import hashlib
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NoReturn

import mlx.core as mx
import pytest

from mlx_music_similarity._mlx import flattened_parameters
from mlx_music_similarity.assets._download import Asset, Fetcher, has_hash
from mlx_music_similarity.audio._spec import AudioSpec
from mlx_music_similarity.errors import AnalysisError
from mlx_music_similarity.methods import DiscogsEffnet, _base
from mlx_music_similarity.methods._base import Method
from mlx_music_similarity.methods.discogs_effnet import _weights
from mlx_music_similarity.nn._efficientnet import EfficientNetB0
from mlx_music_similarity.pipeline._runner import Decoder

# How long the wait for a thread to end may take once a test is over, in seconds. A thread
# ends in a moment unless the test or the code it tests is broken, so this only decides how
# soon that shows.
TIMEOUT = 10.0


# The cache folder.


@pytest.fixture(autouse=True)
def temporary_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Have the package keep the files of methods in a folder of the test's temporary folder.

    Every test gets this without naming it: the environment variable that names the cache
    folder is set for as long as the test runs, so code that asks where the cache is, with
    the environment of the process, is told this folder and never the one of the user. A
    test that wants to know the folder names this helper and is given it. The folder is not
    made here.
    """
    folder = tmp_path / "cache"
    monkeypatch.setenv("MLX_MUSIC_SIMILARITY_CACHE", str(folder))
    return folder


@pytest.fixture
def place_file(temporary_cache: Path) -> Callable[[Method, str, bytes], Path]:
    """Give a function that puts a file of a method into the cache by hand, as a user might.

    It takes the method, the name of the file and the bytes for the file to hold. The file is
    written into the folder of the cache that belongs to the method at its version, which is
    made if need be, and a file that is there under the name is replaced. The package is not
    asked where that folder is: the function works it out from the layout of the cache.

    It returns the path of the file.
    """

    def place_file(method: Method, name: str, content: bytes) -> Path:
        folder = temporary_cache / method.name / str(method.version)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_bytes(content)
        return path

    return place_file


# Stand-ins.


@pytest.fixture
def make_every_file_unreadable(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Give a switch that makes every file count as unreadable from the moment it is called.

    It replaces the readability check, so that no test depends on file modes.
    """

    def switch() -> None:
        monkeypatch.setattr("mlx_music_similarity._files.is_readable", lambda path: False)

    return switch


@pytest.fixture
def put_ffmpeg_at(monkeypatch: pytest.MonkeyPatch) -> Callable[[str | None], None]:
    """Give a switch that decides what a search of the system path for ffmpeg finds.

    Called with a location, it makes ffmpeg count as installed there, and called with None it
    makes ffmpeg count as missing. It replaces the search, so that no test depends on what is
    installed on the machine. The search finds nothing under any other name.
    """

    def switch(location: str | None) -> None:
        def which(name: str) -> str | None:
            return location if name == "ffmpeg" else None

        monkeypatch.setattr("mlx_music_similarity.audio._ffmpeg.which", which)

    return switch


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


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the test fail if the package is about to open an address over the network.

    Every test gets this without naming it: for as long as the test runs, what the package
    opens an address with is replaced by something that opens nothing and fails the test,
    saying which address it was. So no test can use the network, whatever it forgets. A test
    of the code that opens an address puts a stand-in of its own in the same place.
    """

    def refuse(url: object, *args: object, **kwargs: object) -> NoReturn:
        pytest.fail(
            f"the test was about to open {url} over the network. Give it a stand-in for "
            "what fetches a file, or for what opens an address"
        )

    monkeypatch.setattr("mlx_music_similarity.assets._fetcher.urlopen", refuse)


# What a test chooses to be found at each address: the bytes of the file there, or the error
# that fetching from there raises.
type Found = Mapping[str, bytes | BaseException]


class StandInFetcher:
    """A stand-in for fetching over the network, which finds at each address what a test chose.

    Attributes:
        fetched: The address of each call, added as the call is made.
    """

    def __init__(self, found: Found) -> None:
        self._found = dict(found)
        self.fetched: list[str] = []

    def __call__(self, url: str, path: Path) -> None:
        """Write the bytes chosen for `url` into the file at `path`, or fail as chosen for it.

        A fetch that fails has written the start of a file by then, as one that is cut off
        part of the way has.
        """
        self.fetched.append(url)
        outcome = self._found[url]
        if isinstance(outcome, BaseException):
            path.write_bytes(b"the start of a file")
            raise outcome
        path.write_bytes(outcome)


@pytest.fixture
def stand_in_fetcher() -> Callable[[Found], tuple[Fetcher, list[str]]]:
    """Give a function that returns a stand-in for fetching over the network.

    It takes what is found at each address: the bytes of the file there, or the error that
    fetching from there raises, which may be an interruption. The stand-in writes those bytes
    into the file it is told to write. When it is to fail, it writes the start of a file and
    then raises the error. An address that was not named ends the call with a `KeyError`.

    The function returns the stand-in, to hand to the code that fetches, and with it a list
    that an address is added to each time the stand-in is asked to fetch from it, in the
    order of the calls.
    """

    def stand_in_fetcher(found: Found) -> tuple[Fetcher, list[str]]:
        fetcher = StandInFetcher(found)
        return fetcher, fetcher.fetched

    return stand_in_fetcher


@pytest.fixture
def fetch_as(
    monkeypatch: pytest.MonkeyPatch,
    stand_in_fetcher: Callable[[Found], tuple[Fetcher, list[str]]],
) -> Callable[[Found], list[str]]:
    """Give a function that puts a stand-in where the package has the files of a method fetched.

    It takes what is found at each address, as `stand_in_fetcher` does: the bytes of the
    file there, or the error that fetching from there raises. From then on, until the test
    ends, fetching the files of a method reaches nothing outside the test. Calling the
    function again puts a new stand-in in place of the last.

    It returns a list that an address is added to each time the stand-in is asked to fetch
    from it, in the order of the calls.
    """

    def fetch_as(found: Found) -> list[str]:
        fetcher, fetched = stand_in_fetcher(found)
        monkeypatch.setattr("mlx_music_similarity.methods._assets._fetch", fetcher)
        return fetched

    return fetch_as


# Readers.


@pytest.fixture
def is_evaluated() -> Callable[[mx.array], bool]:
    """Give a function that tells whether an array holds its values already.

    The function does not make MLX work the values out, so a test can use it to see whether
    something else did.
    """

    def is_evaluated(array: mx.array) -> bool:
        try:
            # MLX only tells the size of the memory behind an array that has been evaluated.
            mx.get_array_buffer_size(array)
        except ValueError:
            return False
        return True

    return is_evaluated


# Methods.


@dataclass(frozen=True, kw_only=True)
class FakeMethod(Method):
    """A method that needs no model and no weights, with sums a test can do by hand.

    The vector of a track is `scale` times the mean of its slices of `length` samples.
    """

    length: int
    scale: float

    def prepare(self, samples: mx.array) -> mx.array:
        """Cut the samples into slices of `length`, leaving out what is over at the end."""
        count = samples.shape[0] // self.length
        return samples[: count * self.length].reshape(count, self.length)

    def compute(self, items: mx.array, files: Path | None = None) -> mx.array:
        """Multiply every value by `scale`. No file is needed for that, so `files` is ignored."""
        return items * self.scale

    def combine(self, results: mx.array) -> mx.array:
        """Take the mean of the results, value by value."""
        return results.mean(axis=0)


@dataclass(frozen=True, kw_only=True)
class ChoosyFakeMethod(FakeMethod):
    """The same method, except that it turns away a track with fewer than `shortest` samples.

    It tells without working anything out, since the shape of an array is known before its
    values are.
    """

    shortest: int

    def prepare(self, samples: mx.array) -> mx.array:
        """Cut the samples into slices as before, unless there are too few of them."""
        count = samples.shape[0]
        if count < self.shortest:
            raise AnalysisError(
                f"a track needs at least {self.shortest} samples, and this one has {count}"
            )
        return super().prepare(samples)


@pytest.fixture
def fake_method() -> Callable[..., Method]:
    """Give a function that returns a stand-in for an analysis method, set up as asked.

    The stand-in takes mono samples at 8000 a second. It cuts them into slices of `length`
    samples, leaving out what is over at the end, multiplies each slice by `scale`, and
    gives a track the mean of its slices as its vector, so a vector has `length` values.
    `length` and `scale` are its settings. Every argument is given by name, and one that is
    left out keeps the value below.

    Given `shortest`, the stand-in also turns away a track with fewer samples than that: its
    prepare step raises `AnalysisError` for one. `shortest` is then a third setting.

    Given `assets`, the stand-in declares them as the files it needs, and given
    `licence_notice`, it declares that as what to say before they are fetched. It never
    reads a file, and neither of the two is a setting.
    """

    def fake_method(
        *,
        name: str = "fake",
        version: int = 1,
        length: int = 3,
        scale: float = 2.0,
        batch_size: int = 8,
        shortest: int | None = None,
        assets: Sequence[Asset] = (),
        licence_notice: str = "",
    ) -> Method:
        audio = AudioSpec(sample_rate=8_000, channels=1)
        if shortest is None:
            return FakeMethod(
                name=name,
                version=version,
                audio=audio,
                batch_size=batch_size,
                assets=tuple(assets),
                licence_notice=licence_notice,
                length=length,
                scale=scale,
            )
        return ChoosyFakeMethod(
            name=name,
            version=version,
            audio=audio,
            batch_size=batch_size,
            assets=tuple(assets),
            licence_notice=licence_notice,
            length=length,
            scale=scale,
            shortest=shortest,
        )

    return fake_method


@pytest.fixture
def before_step(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[str, Callable[[mx.array], object]], None]:
    """Give a function that puts a hook at the start of a step of the stand-in method.

    It takes the name of the step, "prepare" or "compute", and the hook. From then on, until
    the test ends, the hook is called with what the step was given, on the thread calling the
    step, before the step does its work. What the hook raises is raised in place of the step.

    The hook is on every stand-in that `fake_method` gives, whenever it was made. One made
    with `shortest` turns a track away before its prepare step gets as far as the hook.
    """

    def before_step(step: str, hook: Callable[[mx.array], object]) -> None:
        inner: Callable[..., mx.array] = getattr(FakeMethod, step)

        # The compute step is also given the folder of the method's files, which is passed
        # on as it came. The hook is given the array alone.
        def watched(self: Method, array: mx.array, *rest: Path | None) -> mx.array:
            hook(array)
            return inner(self, array, *rest)

        monkeypatch.setattr(FakeMethod, step, watched)

    return before_step


@pytest.fixture
def checked_files(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Give a list of the files that were looked at to see whether a method can be used.

    From the moment a test is given this, until it ends, the path of a file is added to the
    list each time the file is held against the hash pinned for it, in the order of the
    calls. Whatever asked gets the answer it would have got. The one step that finds which
    files of a method are not in place does the looking for every caller, so what `download`
    looks at is on the list as well, and so is a file it has fetched and checks.
    """
    checked: list[Path] = []

    def watched(path: Path, sha256: str) -> bool:
        checked.append(path)
        return has_hash(path, sha256)

    monkeypatch.setattr("mlx_music_similarity.assets._download.has_hash", watched)
    return checked


@pytest.fixture
def register_method() -> Iterator[Callable[[str, Callable[[], Method]], None]]:
    """Give the function that registers a method under a name, for this test only.

    The names are kept for the whole process. So the names known when the test starts are
    put back when it ends, however it ends, and no test sees what another one registered.
    """
    before = dict(_base._makers)
    yield _base.register_method
    _base._makers.clear()
    _base._makers.update(before)


@pytest.fixture
def discogs_effnet_weights(
    place_file: Callable[[Method, str, bytes], Path], monkeypatch: pytest.MonkeyPatch
) -> EfficientNetB0:
    """Put weights drawn at random where Discogs-EffNet looks for its own, and pin it to them.

    The method is pinned to the hash of one file of weights, which no test has. So a network
    is made with weights drawn at random, and its parameters are written as the file of the
    method, into the folder of the cache that belongs to the method. Then the description of
    that file, which the method reads when it is made, is replaced by one with the hash of
    what was written. Its name and its address stay as they are.

    From then on, until the test ends, a `DiscogsEffnet` finds its file in place and computes
    with these weights, however it is made: by its class, by its name, or as the default of
    the package. One that was made before still has the hash it was made with.

    The generator of MLX is seeded first, so the weights are the same on every run.

    The network that was written is returned, holding its values, for a test that wants to
    know what the method should make of something.
    """
    mx.random.seed(0)
    network = EfficientNetB0()
    mx.eval(network.parameters())
    # The helper makes the folder and gives the place of the file. MLX then writes there.
    path = place_file(DiscogsEffnet(), _weights.WEIGHTS.name, b"")
    mx.save_safetensors(str(path), dict(flattened_parameters(network)))
    written = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(_weights, "WEIGHTS", replace(_weights.WEIGHTS, sha256=written))
    return network


# Threads.


@pytest.fixture
def start_call() -> Iterator[Callable[[Callable[[], object]], Future[object]]]:
    """Give a function that makes a call on a thread of its own, and returns a future for it.

    The future is given what the call returned, or the error it raised. A test that expects
    the call to return asks the future for its result, which raises the error if there was
    one. A test that expects the call to raise asks the future for its exception, which is
    None if there was none. Either way the test gives a time limit, and fails if the call has
    not ended by then.

    Every thread started this way is joined when the test ends, however it ends.
    """
    threads: list[threading.Thread] = []

    def start_call(call: Callable[[], object]) -> Future[object]:
        future: Future[object] = Future()

        def run() -> None:
            try:
                future.set_result(call())
            except Exception as error:
                future.set_exception(error)

        # A thread that a broken test left waiting must not keep the test run from ending.
        thread = threading.Thread(target=run, daemon=True)
        threads.append(thread)
        thread.start()
        return future

    yield start_call
    for thread in threads:
        thread.join(TIMEOUT)
    assert not any(thread.is_alive() for thread in threads)
